"""Trusted streaming model sidecar. Runs in a separate, stdlib-only Python image."""

from __future__ import annotations

import gzip
import http.client
import json
import re
import select
import ssl
import sys
import threading
import time
import uuid
from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address, IPv4Interface
from typing import Any, BinaryIO, cast
from urllib.parse import urlsplit

from extract_bench.inference.agents import gemini, translated
from extract_bench.utils.gemini_pricing import cost_from_request_usage

PATH = "/v1/chat/completions"
MESSAGES = "/v1/messages"
RESPONSES = "/v1/responses"
# Only recognize published, identically priced snapshots in upstream replies.
# https://developers.openai.com/api/docs/models/gpt-5.4 and /gpt-5.5
# The client must still request the exact configured model.
_RESPONSE_SNAPSHOTS = {"gpt-5.4": "gpt-5.4-2026-03-05", "gpt-5.5": "gpt-5.5-2026-04-23"}


def _requests_web(body: dict[str, Any]) -> bool:
    """Reject hosted web tools and CLI web functions before forwarding a model call."""
    if "web_search_options" in body:
        return True
    tools = body.get("tools")
    if not isinstance(tools, list):
        return False
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        # OpenAI and Anthropic suffix tool types with preview or API versions.
        kind = tool.get("type")
        if isinstance(kind, str) and kind.startswith(("web_search", "web_fetch")):
            return True
        if kind == "namespace" and _requests_web(tool):
            return True
        function = tool.get("function", tool)
        if isinstance(function, dict) and function.get("name") in ("WebSearch", "WebFetch", "web_search", "web_fetch"):
            return True
    return False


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
    return priced_tokens(counts, rates)


def priced_tokens(counts: dict[str, int], rates: dict[str, float]) -> dict[str, Any]:
    if any(type(n) is not int or n < 0 for n in counts.values()) or sum(counts.values()) == 0:
        raise StreamError("invalid_counters")
    cost = sum(Decimal(str(rates[key])) * n for key, n in counts.items()) / 1_000_000
    return {"tokens": counts, "cost_usd": float(cost)}


def response_usage(usage: dict[str, Any], rates: dict[str, float]) -> dict[str, Any]:
    details = usage.get("input_tokens_details", {})
    if not isinstance(details, dict):
        raise StreamError("invalid_details")
    prompt = usage.get("input_tokens")
    cached = details.get("cached_tokens", 0)
    write = details.get("cache_write_tokens", usage.get("cache_write_input_tokens", 0))
    if type(prompt) is not int or type(cached) is not int or type(write) is not int:
        raise StreamError("invalid_counters")
    counts = {"input": prompt - cached - write, "cached": cached, "write": write, "output": usage["output_tokens"]}
    lifetimes = details.get("cache_write_tokens_details")
    if lifetimes is not None:
        short, extended = lifetimes["ttl_30m_tokens"], lifetimes["ttl_12h_tokens"]
        if type(short) is not int or type(extended) is not int or short + extended != write:
            raise StreamError("invalid_cache_writes")
        counts["write"] = short
        if extended != 0:
            counts["write_12h"] = extended
    return priced_tokens(counts, rates)


def message_usage(usage: dict[str, Any], rates: dict[str, float]) -> dict[str, Any]:
    creation = usage.get("cache_creation") or {}
    write = usage.get("cache_creation_input_tokens", 0)
    hourly = creation.get("ephemeral_1h_input_tokens", 0)
    if type(write) is not int or type(hourly) is not int:
        raise StreamError("invalid_counters")
    short = creation.get("ephemeral_5m_input_tokens", write - hourly)
    if type(short) is not int or short + hourly != write:
        raise StreamError("invalid_cache_writes")
    if any((usage.get("server_tool_use") or {}).values()):
        raise StreamError("unpriced_tool")
    return priced_tokens(
        {
            "input": usage["input_tokens"],
            "cached": usage.get("cache_read_input_tokens", 0),
            "write": short,
            "write_hour": hourly,
            "output": usage["output_tokens"],
        },
        rates,
    )


def provider_id(value: object) -> str | None:
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", value) is not None:
        return value
    return None


class Stream:
    """Observe SSE deltas without persisting their contents or inferring token counts."""

    def __init__(self) -> None:
        self.started = time.monotonic()
        self.first_event_ms: float | None = None
        self.first_output_ms: float | None = None
        self.charged = False
        self.reason: str | None = None
        self.events = 0
        self.content = 0
        self.reasoning = 0
        self.tools = 0
        self.other = 0
        self.finish: str | None = None
        self.completion_id: str | None = None
        self.done = False
        self.message: dict[str, Any] | None = None
        self.final_delta = False
        self.client_disconnected = False

    def elapsed_ms(self) -> float:
        return (time.monotonic() - self.started) * 1000

    def event_time(self) -> float:
        elapsed = self.elapsed_ms()
        if self.first_event_ms is None:
            self.first_event_ms = elapsed
        return elapsed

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

    def has_output(self, event: dict[str, Any]) -> bool:
        if self.content + self.reasoning + self.tools > 0:
            return True
        kind = event.get("type")
        if kind == "content_block_delta":
            delta = event.get("delta", {})
            return any(delta.get(k) for k in ("text", "thinking", "partial_json"))
        if kind == "content_block_start":
            return bool(event.get("content_block", {}).get("type") == "tool_use")
        if kind == "response.output_item.added":
            return bool(event.get("item", {}).get("type") == "function_call")
        if kind in ("response.completed", "response.incomplete"):
            return len(event.get("response", {}).get("output", [])) > 0
        return (
            isinstance(kind, str)
            and kind.startswith("response.")
            and kind.endswith(".delta")
            and bool(event.get("delta"))
        )

    def native(self, path: str, event: dict[str, Any], model: str, rates: dict[str, float]) -> dict[str, Any] | None:
        """Responses reports a final bill. Messages splits cumulative usage across start and delta."""
        kind = event["type"]
        if self.done or kind == "error":
            raise StreamError("unexpected_event")
        if path == RESPONSES:
            if kind == "response.failed":
                self.reason = "response_failed"
            elif kind not in ("response.completed", "response.incomplete"):
                return None
            response = event["response"]
            if response["model"] not in (model, _RESPONSE_SNAPSHOTS.get(model, model)):
                raise StreamError("unexpected_model")
            self.done = True
            self.completion_id = provider_id(response.get("id"))
            return response_usage(response["usage"], rates)
        if kind == "message_start":
            message = event["message"]
            if message["model"] != model or self.message is not None:
                raise StreamError("unexpected_model")
            self.completion_id = provider_id(message.get("id"))
            self.message = dict(message["usage"])
            # Input and cache charges are already known before generation finishes.
            initial_output = self.message.pop("output_tokens", 0)
            inputs = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
            if initial_output > 0 or any(self.message.get(key, 0) > 0 for key in inputs):
                return message_usage({**self.message, "output_tokens": initial_output}, rates)
        elif kind == "message_delta" and self.message is not None:
            if self.final_delta:
                raise StreamError("unexpected_event")
            self.message.update({k: v for k, v in event["usage"].items() if v is not None})
            # A terminal delta already contains the final counters. Persist the
            # charge before waiting for the separate message_stop delimiter.
            if event.get("delta", {}).get("stop_reason") is not None:
                self.final_delta = True
            if "output_tokens" in self.message:
                return message_usage(self.message, rates)
        elif kind == "message_stop":
            if self.message is None:
                raise StreamError("missing_message_start")
            self.done = True
            if not self.final_delta:
                return message_usage(self.message, rates)
        return None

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
        # Host and container monotonic clocks need not share an epoch. The outer
        # process deadline still bounds the entire stream, including active reads.
        self.deadline = time.monotonic() + config["remaining_s"]
        interface = IPv4Interface(address[0])
        self.clients = interface.network
        self.wire: BinaryIO | gzip.GzipFile | None = None
        self.journal: BinaryIO | None = None
        self.translation = config.get("translation")
        self.google = config.get("gemini")
        self.attempt = config.get("attempt", "")
        self.closing = threading.Event()
        self.failure: Exception | None = None
        self.endpoint = urlsplit(config["url"])
        if (
            (self.endpoint.scheme != "https" and not (self.endpoint.scheme == "http" and interface.ip.is_loopback))
            or self.endpoint.hostname is None
            or self.endpoint.username is not None
            or self.endpoint.query
            or self.endpoint.fragment
            or not self.endpoint.path.startswith("/")
        ):
            raise ValueError("Expected a fixed HTTPS endpoint")
        self.route = config.get("route", PATH)
        if self.route not in (PATH, MESSAGES, RESPONSES, "gemini"):
            raise ValueError("Unsupported proxy route")
        self.request_tier = config.get("request_tier")
        self.threshold = config.get("session_threshold")
        self.long_context = False
        self.uplift = Decimal(0)
        self.key = config["key"]
        self.model = config["model"]
        self.rates = config["rates"]
        self.limit = config["max_cost_usd"]
        self.spent = Decimal(0)
        self.pending: dict[str, Decimal] = {}
        self.lock = threading.Lock()
        self.tls = ssl.create_default_context()
        self.tls.set_alpn_protocols(["http/1.1"])
        self._idle: list[http.client.HTTPConnection] = []
        self.stopped = threading.Event()
        super().__init__((str(interface.ip), address[1]), Handler)

    def verify_request(self, request: Any, client_address: tuple[str, int]) -> bool:
        # Reject traffic from any other network attached to this container.
        return IPv4Address(client_address[0]) in self.clients

    def upstream(self) -> http.client.HTTPConnection:
        if self.endpoint.scheme == "http":
            return http.client.HTTPConnection(self.endpoint.hostname, self.endpoint.port)
        return http.client.HTTPSConnection(self.endpoint.hostname, self.endpoint.port, context=self.tls)

    def acquire(self) -> http.client.HTTPConnection | None:
        # Streaming requests can spend most of their time waiting for HTTP headers.
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            return None
        # Readability before sending a request means an idle peer closed the
        # socket or sent unexpected data. Never retry a POST after sending it.
        with self.lock:
            while len(self._idle) > 0:
                conn = self._idle.pop()
                if conn.sock is not None and len(select.select([conn.sock], [], [], 0)[0]) == 0:
                    break
                conn.close()
            else:
                conn = self.upstream()
        if self.translation is not None:
            remaining = min(remaining, self.translation["timeout_s"])
        # HTTPConnection reads timeout on connect. An already connected socket
        # also needs the new limit after the short response cleanup timeout.
        conn.timeout = remaining
        if conn.sock is not None:
            conn.sock.settimeout(remaining)
        return conn

    def release(self, conn: http.client.HTTPConnection, response: http.client.HTTPResponse | None) -> None:
        if response is not None and conn.sock is not None and not response.will_close:
            # The last SSE data line precedes the blank line and HTTP chunk
            # terminator. Only cache a fully consumed response. Bound cleanup
            # so a missing terminator cannot consume the rest of the budget.
            try:
                conn.sock.settimeout(0.1)
                # Read past a possible CRLF to confirm the HTTP body ended.
                tail = response.read(3)
                if response.isclosed() and response.length in (None, 0) and tail in (b"", b"\n", b"\r\n"):
                    with self.lock:
                        if len(self._idle) < 2:
                            self._idle.append(conn)
                            return
            except (OSError, http.client.HTTPException):
                # The final event was already accounted for. Discard this socket.
                pass
        conn.close()

    def server_close(self) -> None:
        super().server_close()
        for conn in self._idle:
            conn.close()
        self._idle.clear()

    def capture(self, call: str, kind: str, payload: bytes, elapsed_ms: float) -> None:
        """Frame private JSON separately from the accounting journal on the controller pipe."""
        if self.wire is None:
            return
        # Only parsed model traffic goes into the trace. Never include HTTP headers,
        # raw error bodies or the credential even if a provider echoes it.
        secrets = [self.key]
        if self.google is not None:
            secrets.extend(self.google["headers"].values())
        if any(len(secret) > 0 and secret.encode() in payload for secret in secrets):
            payload = b'{"redacted":true}'
        with self.lock:
            meta = {"request_id": call, "time": datetime.now(UTC).isoformat(), "kind": kind, "elapsed_ms": elapsed_ms}
            line = json.dumps(meta).encode()[:-1] + b',"body":' + payload + b"}\n"
            self.wire.write((b"@" if self.journal is None else b"") + line)
            self.wire.flush()

    def record(self, request_id: str, phase: str, **fields: Any) -> None:
        with self.lock:
            # Price cumulative snapshots at the same tier as final usage. Only
            # the last snapshot counts if the stream ends before settlement.
            if phase in {"progress", "usage"} and self.request_tier is not None:
                threshold, premium = self.request_tier
                tokens = fields["tokens"]
                if sum(tokens.values()) - tokens["output"] > threshold:
                    fields.update(priced_tokens(tokens, premium))
                    fields["long_context"] = True
            if phase == "progress":
                self.pending[request_id] = Decimal(str(fields["cost_usd"]))
            if phase == "end" and request_id in self.pending:
                self.spent += self.pending.pop(request_id)
            if phase == "usage":
                self.pending.pop(request_id, None)
                # One oversized prompt triggers the full-session premium. Repeated
                # shorter prompts (often with cached history) cannot trigger it.
                if self.threshold is not None:
                    tokens = fields["tokens"]
                    self.long_context |= sum(tokens.values()) - tokens["output"] > self.threshold
                    self.uplift += (
                        sum(
                            Decimal(str(self.rates[k])) * n * (Decimal("0.5") if k == "output" else 1)
                            for k, n in tokens.items()
                        )
                        / 1_000_000
                    )
                    if self.long_context:
                        fields["session_uplift_usd"] = float(self.uplift)
                        fields["cost_usd"] += float(self.uplift)
                        self.uplift = Decimal(0)
                self.spent += Decimal(str(fields["cost_usd"]))
            if self.limit is not None and self.spent + sum(self.pending.values()) >= Decimal(str(self.limit)):
                self.stopped.set()
            event = {"time": datetime.now(UTC).isoformat(), "request_id": request_id, "phase": phase, **fields}
            data = json.dumps(event, allow_nan=False)
            if self.journal is None:
                print(data, flush=True)
            else:
                try:
                    self.journal.write(data.encode() + b"\n")
                    self.journal.flush()
                except OSError as error:
                    self.failure = error
                    self.stopped.set()
                    raise


@contextmanager
def serving(gateway: Gateway) -> Generator[None]:
    """Stop accepting calls before draining workers so the final bill includes late replies."""
    with gateway:
        gateway.record(
            "",
            "ready",
            model=gateway.model,
            usd_per_million=gateway.rates,
            request_tier=gateway.request_tier,
            session_threshold=gateway.threshold,
        )
        thread = threading.Thread(target=gateway.serve_forever, args=(0.05,))
        thread.start()
        try:
            yield
        finally:
            gateway.closing.set()
            gateway.shutdown()
            thread.join()
    if gateway.failure is not None:
        raise RuntimeError("Proxy journal failed") from gateway.failure


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        # No request paths, headers or diagnostic bodies in logs.
        return

    def do_GET(self) -> None:
        gateway = cast(Gateway, self.server)
        if gateway.google is not None:
            self._handle()
            return
        if gateway.translation is not None and urlsplit(self.path).path == "/v1/models":
            body = json.dumps(translated.catalog(gateway.translation)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if gateway.endpoint.hostname != "api.meta.ai" or self.path != "/muse-code/models":
            self.send_error(404)
            return
        upstream = gateway.acquire()
        if upstream is None:
            self.send_error(504)
            return
        try:
            upstream.request("GET", self.path, headers={"Authorization": f"Bearer {gateway.key}"})
            response = upstream.getresponse()
            if response.status != 200:
                self.send_error(502)
                return
            catalog = response.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(catalog)))
            self.end_headers()
            self.wfile.write(catalog)
        finally:
            gateway.release(upstream, None)

    def do_POST(self) -> None:
        self._handle()

    def _prepare(self) -> tuple[str, str, dict[str, str], dict[str, Any], gemini.Relay | None, bool]:
        gateway = cast(Gateway, self.server)
        self.connection.settimeout(60)
        if self.headers.get("Transfer-Encoding") is not None:
            raise ValueError
        path = gateway.endpoint.path
        model = gateway.model
        headers = {"Content-Type": "application/json"}
        relay = None
        billable = True
        size = int(self.headers.get("Content-Length", "0"))
        if not 0 <= size <= 128 * 1024 * 1024:
            raise ValueError
        body = json.loads(self.rfile.read(size)) if self.command == "POST" else {}
        if not isinstance(body, dict) or _requests_web(body):
            raise ValueError
        if gateway.google is not None:
            relative, model, billable = gemini.target(self.command, self.path, body)
            path = path.rstrip("/") + relative
            early = gateway.google["early_headers"] and urlsplit(relative).path.endswith(":streamGenerateContent")
            relay = gemini.Relay(self, early, gateway.closing)
            headers.update({"x-goog-api-key": gateway.key, **gateway.google["headers"]})
            for name in ("accept", "user-agent", "x-goog-api-client"):
                if name in self.headers:
                    headers[name] = self.headers[name]
        else:
            if self.path not in ({MESSAGES, MESSAGES + "?beta=true"} if gateway.route == MESSAGES else {gateway.route}):
                raise ValueError
            if body.get("model") != model or body.get("stream") is not True:
                raise ValueError
            if gateway.route == PATH:
                body["stream_options"] = {"include_usage": True}
            elif (
                body.get("service_tier") not in (None, "auto", "default", "standard_only")
                or body.get("speed") is not None
                or body.get("inference_geo") not in (None, "global")
            ):
                raise ValueError
            if gateway.translation is not None:
                body = translated.request(body, gateway.translation)
            if gateway.route == MESSAGES:
                headers["x-api-key"] = gateway.key
                headers["anthropic-version"] = "2023-06-01"
                if "anthropic-beta" in self.headers:
                    headers["anthropic-beta"] = self.headers["anthropic-beta"]
            else:
                headers["Authorization"] = f"Bearer {gateway.key}"
        return path, model, headers, body, relay, billable

    def _handle(self) -> None:
        gateway = cast(Gateway, self.server)
        try:
            path, model, headers, body, relay, billable = self._prepare()
        except ValueError:
            self.send_error(400)
            return
        if gateway.stopped.is_set():
            self.send_error(402)
            return
        call = uuid.uuid4().hex
        if relay is not None:
            headers["x-bf-lh-bench-request-id"] = call
            headers["x-bf-lh-bench-attempt"] = gateway.attempt
        encoded = json.dumps(body, separators=(",", ":")).encode()
        gateway.capture(call, "request", encoded, 0)
        headers_ms = None
        stream = Stream()
        status = None
        request_id = None
        upstream = gateway.acquire()
        if upstream is None:
            self.send_error(504)
            return
        reusable = None
        try:
            if billable:
                gateway.record(call, "start", model=model, connection_reused=upstream.sock is not None)
            with relay.watch(upstream) if relay is not None else nullcontext():
                upstream.request(self.command, path, body=encoded if self.command == "POST" else None, headers=headers)
                if relay is not None:
                    relay.socket = upstream.sock
                response = upstream.getresponse()
                headers_ms = stream.elapsed_ms()
                status = response.status
                request_id = provider_id(
                    response.getheader("x-request-id")
                    or response.getheader("x-tc-requestid")
                    or response.getheader("x-bf-request-id")
                )
                if relay is not None:
                    self._gemini(response, stream, call, model, relay, billable)
                    if status == 200:
                        reusable = response
                    return
            if status != 200:
                stream.reason = "rate_limited" if status == 429 else "upstream_http"
                self.send_error(status if 400 <= status < 600 else 502)
                return
            if gateway.translation is not None:
                self._translated(response, stream, call)
                reusable = response
                return
            self._stream(response, stream, call)
            if stream.charged:
                reusable = response
        except (OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, http.client.HTTPException) as exc:
            stream.reason = str(exc) if isinstance(exc, StreamError) else type(exc).__name__
            self.close_connection = True
        finally:
            if relay is not None and relay.disconnected.is_set():
                stream.client_disconnected = True
                stream.reason = "client_disconnected"
            # A gap affects only this document's listener. Bound exposure even
            # when a client automatically retries requests without usage.
            if billable and (
                status in {401, 402, 403}
                or (not stream.charged and status != 429)
                or stream.reason == "unexpected_model"
                or (stream.final_delta and not stream.done)
            ):
                gateway.stopped.set()
            if billable and gateway.failure is None:
                gateway.record(
                    call,
                    "end",
                    upstream_status=status,
                    provider_request_id=request_id,
                    elapsed_ms=stream.elapsed_ms(),
                    headers_ms=headers_ms,
                    first_event_ms=stream.first_event_ms,
                    first_output_ms=stream.first_output_ms,
                    reason=stream.reason,
                    stream=stream.result(),
                )
            gateway.release(upstream, reusable)
        if stream.done and not stream.client_disconnected:
            try:
                self.wfile.write(b"data: [DONE]\n\n" if gateway.route == PATH else b"\n")
            except OSError:
                self.close_connection = True

    def _gemini(
        self,
        response: http.client.HTTPResponse,
        stream: Stream,
        call: str,
        model: str,
        relay: gemini.Relay,
        billable: bool,
    ) -> None:
        gateway = cast(Gateway, self.server)
        usage: dict[str, Any] = {}
        bill = None
        if response.status != 200:
            stream.reason = "rate_limited" if response.status == 429 else "upstream_http"
        for payload, raw in relay.frames(response):
            elapsed = stream.event_time()
            if payload not in (b"", b"[DONE]"):
                value = json.loads(payload)
                for item in value if isinstance(value, list) else [value]:
                    if "error" in item:
                        stream.reason = "response_error"
                    if stream.first_output_ms is None and len(item.get("candidates", [])) > 0:
                        stream.first_output_ms = elapsed
                    if billable and "usageMetadata" in item:
                        usage.update(item["usageMetadata"])
                        version = provider_id(item.get("modelVersion", model))
                        cost = cost_from_request_usage(version, usage) if version is not None else None
                        if cost is None:
                            bill = None
                        else:
                            prompt = usage["promptTokenCount"]
                            cached = usage.get("cachedContentTokenCount", 0)
                            tokens = {
                                "input": prompt - cached,
                                "cached": cached,
                                "output": usage["totalTokenCount"] - prompt,
                            }
                            bill = {"cost_usd": cost, "tokens": tokens, "model": version}
                            gateway.record(call, "progress", **bill)
                gateway.capture(call, "event", json.dumps(value).encode(), elapsed)
            relay.cli.write(raw)
        if bill is not None and response.status == 200:
            gateway.record(call, "usage", **bill)
            stream.charged = True
        elif billable and stream.reason is None:
            stream.reason = "missing_usage"
        stream.done = True

    def _translated(self, response: http.client.HTTPResponse, stream: Stream, call: str) -> None:
        gateway = cast(Gateway, self.server)
        reply = json.loads(response.read())
        stream.first_event_ms = stream.elapsed_ms()
        gateway.capture(call, "response", json.dumps(reply).encode(), stream.first_event_ms)
        if reply.get("model", gateway.model) != gateway.model:
            raise StreamError("unexpected_model")
        tokens = None
        if reply.get("usage") is None:
            stream.reason = "missing_usage"
            gateway.stopped.set()
        else:
            bill = token_usage(translated.counters(reply["usage"]), gateway.rates)
            gateway.record(call, "usage", **bill)
            stream.charged = True
            tokens = bill["tokens"]
        payload = translated.events(reply, gateway.model, tokens)
        stream.first_output_ms = stream.first_event_ms
        stream.done = True
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(payload)
        except OSError:
            stream.client_disconnected = True

    def _stream(self, response: http.client.HTTPResponse, stream: Stream, call: str) -> None:
        gateway = cast(Gateway, self.server)
        if response.headers.get_content_type() != "text/event-stream":
            stream.reason = "unexpected_content_type"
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
                elapsed = stream.event_time()
                payload = line[5:].strip()
                if payload == b"[DONE]" and gateway.route == PATH:
                    gateway.capture(call, "done", b'"[DONE]"', elapsed)
                    stream.done = True
                    if not stream.charged:
                        if stream.content + stream.reasoning + stream.tools > 0:
                            stream.reason = "output_without_usage"
                        elif stream.other > 0:
                            stream.reason = "unknown_delta_without_usage"
                        else:
                            stream.reason = "empty_without_usage"
                    break
                event = json.loads(payload)
                if not isinstance(event, dict) or "error" in event:
                    raise StreamError("upstream_event_error")
                gateway.capture(call, "event", payload, elapsed)
                model = event.get("model", gateway.model)
                if model != gateway.model and not (
                    gateway.route == RESPONSES and model == _RESPONSE_SNAPSHOTS.get(gateway.model, gateway.model)
                ):
                    raise StreamError("unexpected_model")
                stream.observe(event)
                if stream.first_output_ms is None and stream.has_output(event):
                    stream.first_output_ms = elapsed
                if gateway.route != PATH:
                    bill = stream.native(gateway.route, event, gateway.model, gateway.rates)
                    if bill is not None:
                        stream.charged = stream.done or stream.final_delta
                        gateway.record(call, "usage" if stream.charged else "progress", **bill)
                elif event.get("usage") is not None:
                    if stream.charged or not isinstance(event["usage"], dict):
                        raise StreamError("invalid_or_duplicate_usage")
                    counts = token_usage(event["usage"], gateway.rates)
                    gateway.record(call, "usage", **counts)
                    stream.charged = True
            elif line.strip() != b"" and not line.startswith((b":", b"event:")):
                raise StreamError("unexpected_event")
            if not stream.client_disconnected:
                try:
                    self.wfile.write(line)
                except OSError:
                    stream.client_disconnected = True
            if stream.done:
                break
        if not stream.done:
            raise StreamError("incomplete_stream")


def main() -> None:
    config = json.loads(sys.stdin.readline())
    gateway = Gateway((sys.argv[1], 8080), config)
    gateway.wire = sys.stdout.buffer
    with serving(gateway):
        sys.stdin.read()


if __name__ == "__main__":
    main()
