"""Trusted Chat Completions sidecar. Runs in a separate, stdlib-only Python image."""

from __future__ import annotations

import http.client
import json
import re
import socket
import sys
import threading
import time
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, cast
from urllib.parse import urlsplit

PATH = "/v1/chat/completions"


class StreamError(ValueError):
    """Only fixed diagnostic labels may enter the journal."""


def token_usage(usage: dict[str, Any], rates: dict[str, float]) -> dict[str, Any]:
    """Cached input is a subset of prompt tokens. Price each group exactly once."""
    prompt = usage.get("prompt_tokens")
    output = usage.get("completion_tokens")
    details = usage.get("prompt_tokens_details")
    if details is not None and not isinstance(details, dict):
        raise StreamError("invalid_details")
    cached = 0 if details is None else details.get("cached_tokens", 0)
    if type(prompt) is not int or type(output) is not int or type(cached) is not int:
        raise StreamError("invalid_counters")
    if min(prompt, output, cached) < 0 or cached > prompt or prompt + output == 0:
        raise StreamError("invalid_counters")
    counts = {"input": prompt - cached, "cached": cached, "output": output}
    cost = sum(Decimal(str(rates[key])) * n for key, n in counts.items()) / 1_000_000
    return {"tokens": counts, "cost_usd": float(cost)}


def provider_id(value: object) -> str | None:
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", value) is not None:
        return value
    return None


class Stream:
    """Observe SSE deltas without persisting their contents or inferring token counts."""

    def __init__(self) -> None:
        self.events = 0
        self.content = 0
        self.reasoning = 0
        self.tools = 0
        self.other = 0
        self.finish: str | None = None
        self.completion_id: str | None = None
        self.done = False
        self.client_disconnected = False

    def observe(self, event: dict[str, Any]) -> None:
        self.events += 1
        if self.completion_id is None:
            self.completion_id = provider_id(event.get("id"))
        for choice in event.get("choices", []):
            if not isinstance(choice, dict):
                raise StreamError("invalid_choice")
            finish = choice.get("finish_reason")
            if finish is not None:
                self.finish = (
                    finish if finish in ("stop", "length", "tool_calls", "content_filter", "function_call") else "other"
                )
            if "delta" not in choice and ("text" in choice or "message" in choice):
                self.other += 1
            delta = choice.get("delta", {})
            if not isinstance(delta, dict):
                self.other += 1
                continue
            for key, value in delta.items():
                if key == "role" or value in (None, "", [], {}):
                    continue
                if key == "content":
                    self.content += 1
                elif key in ("reasoning", "reasoning_content"):
                    self.reasoning += 1
                elif key in ("function_call", "tool_calls"):
                    self.tools += 1
                else:
                    self.other += 1

    def result(self) -> dict[str, object]:
        return {
            "done": self.done,
            "sse_events": self.events,
            "content_deltas": self.content,
            "reasoning_deltas": self.reasoning,
            "tool_deltas": self.tools,
            "other_deltas": self.other,
            "finish_reason": self.finish,
            "completion_id": self.completion_id,
            "client_disconnected": self.client_disconnected,
        }


class Gateway(ThreadingHTTPServer):
    # Let client disconnects drain through the upstream usage event before exit.
    daemon_threads = False

    def __init__(self, address: tuple[str, int], config: dict[str, Any]) -> None:
        self.endpoint = urlsplit(config["url"])
        if (
            self.endpoint.scheme != "https"
            or self.endpoint.hostname is None
            or self.endpoint.username is not None
            or self.endpoint.query
            or self.endpoint.fragment
            or not self.endpoint.path.startswith("/")
        ):
            raise ValueError("Expected a fixed HTTPS endpoint")
        self.key = config["key"]
        self.model = config["model"]
        self.rates = config["rates"]
        self.limit = config["max_cost_usd"]
        self.spent = Decimal(0)
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        super().__init__(address, Handler)

    def upstream(self) -> http.client.HTTPConnection:
        return http.client.HTTPSConnection(self.endpoint.hostname, self.endpoint.port, timeout=300)

    def record(self, request_id: str, phase: str, **fields: Any) -> None:
        with self.lock:
            if phase == "usage":
                self.spent += Decimal(str(fields["cost_usd"]))
                if self.limit is not None and self.spent >= Decimal(str(self.limit)):
                    self.stopped.set()
            event = {"time": datetime.now(UTC).isoformat(), "request_id": request_id, "phase": phase, **fields}
            print(json.dumps(event, allow_nan=False), flush=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        # No request paths, headers or diagnostic bodies in logs.
        return

    def do_POST(self) -> None:
        gateway = cast(Gateway, self.server)
        self.connection.settimeout(60)
        if self.path != PATH or self.headers.get("Transfer-Encoding") is not None:
            self.send_error(400)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 128 * 1024 * 1024:
                raise ValueError
            body = json.loads(self.rfile.read(size))
            if not isinstance(body, dict) or body.get("model") != gateway.model or body.get("stream") is not True:
                raise ValueError
        except ValueError:
            self.send_error(400)
            return
        if gateway.stopped.is_set():
            self.send_error(402)
            return
        body["stream_options"] = {"include_usage": True}
        upstream = gateway.upstream()
        call = uuid.uuid4().hex
        started = time.monotonic()
        stream = Stream()
        charged = False
        status = None
        request_id = None
        reason = None
        gateway.record(call, "start", model=gateway.model)
        try:
            upstream.request(
                "POST",
                gateway.endpoint.path,
                body=json.dumps(body).encode(),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {gateway.key}"},
            )
            response = upstream.getresponse()
            status = response.status
            request_id = provider_id(response.getheader("x-request-id") or response.getheader("x-tc-requestid"))
            if status != 200:
                reason = "rate_limited" if status == 429 else "upstream_http"
                self.send_error(status if 400 <= status < 600 else 502)
                return
            if response.headers.get_content_type() != "text/event-stream":
                reason = "unexpected_content_type"
                self.send_error(502)
                return
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
            except OSError:
                stream.client_disconnected = True
            for line in response:
                if line.startswith(b"data:"):
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        stream.done = True
                        if not charged:
                            if stream.content + stream.reasoning + stream.tools > 0:
                                reason = "output_without_usage"
                            elif stream.other > 0:
                                reason = "unknown_delta_without_usage"
                            else:
                                reason = "empty_without_usage"
                        break
                    event = json.loads(payload)
                    if not isinstance(event, dict) or "error" in event:
                        raise StreamError("upstream_event_error")
                    if event.get("model", gateway.model) != gateway.model:
                        raise StreamError("unexpected_model")
                    stream.observe(event)
                    if event.get("usage") is not None:
                        if charged or not isinstance(event["usage"], dict):
                            raise StreamError("invalid_or_duplicate_usage")
                        counts = token_usage(event["usage"], gateway.rates)
                        gateway.record(call, "usage", **counts)
                        charged = True
                elif line.strip() != b"" and not line.startswith(b":"):
                    raise StreamError("unexpected_event")
                if not stream.client_disconnected:
                    try:
                        self.wfile.write(line)
                    except OSError:
                        stream.client_disconnected = True
            if not stream.done:
                raise StreamError("incomplete_stream")
        except (OSError, ValueError, TypeError, KeyError, http.client.HTTPException) as exc:
            reason = str(exc) if isinstance(exc, StreamError) else type(exc).__name__
            self.close_connection = True
        finally:
            # A gap affects only this document's sidecar. Bound exposure even
            # when a client automatically retries requests without usage.
            if status in {401, 402, 403} or (not charged and status != 429) or reason == "unexpected_model":
                gateway.stopped.set()
            gateway.record(
                call,
                "end",
                upstream_status=status,
                provider_request_id=request_id,
                elapsed_ms=round((time.monotonic() - started) * 1000),
                reason=reason,
                stream=stream.result(),
            )
            upstream.close()
        if stream.done and not stream.client_disconnected:
            try:
                self.wfile.write(b"data: [DONE]\n\n")
            except OSError:
                self.close_connection = True


def main() -> None:
    config = json.loads(sys.stdin.readline())
    with Gateway((socket.gethostbyname("model-gateway"), 8080), config) as gateway:
        gateway.record("", "ready", model=gateway.model, usd_per_million=gateway.rates)
        thread = threading.Thread(target=gateway.serve_forever)
        thread.start()
        sys.stdin.read()
        gateway.shutdown()
        thread.join()


if __name__ == "__main__":
    main()
