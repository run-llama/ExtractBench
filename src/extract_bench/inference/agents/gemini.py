"""Native Gemini routing and the CLI-specific streaming keepalive."""

from __future__ import annotations

import http.client
import json
import re
import select
import socket
import threading
import time
from collections.abc import Generator, Mapping
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from extract_bench.utils.model_prices import gemini_cli_rates

HEARTBEAT_INTERVAL_S = 15.0
_SSE_FRAME_ENDS = (b"\n\n", b"\r\r", b"\r\n\r\n")
_WEB_TOOLS = {
    "googleSearch",
    "google_search",
    "googleSearchRetrieval",
    "google_search_retrieval",
    "urlContext",
    "url_context",
}


def cost_from_request_usage(model: str, usage: Mapping[str, Any]) -> float | None:
    """Price native CLI requests, including hidden thinking; unsupported accounting stays unknown.

    Benchmark estimates use standard rates, excluding introductory discounts:
    https://ai.google.dev/gemini-api/docs/latest-model
    The CLI's Flash and Pro helpers use the shared standard Gemini pricing maps.
    """
    tokens = request_tokens(model, usage)
    if tokens is None:
        return None
    prompt = tokens["input"] + tokens["cached"]
    cached = tokens["cached"]
    rates = gemini_cli_rates(model, prompt)
    if rates is None:
        return None
    input_rate, output_rate, cache_rate = rates
    return float(((prompt - cached) * input_rate + cached * cache_rate + tokens["output"] * output_rate) / 1e6)


def request_tokens(model: str, usage: Mapping[str, Any]) -> dict[str, int] | None:
    """Normalize one complete Gemini usage snapshot, including thinking."""
    if any(type(usage.get(key)) is not int or usage[key] < 0 for key in ("promptTokenCount", "totalTokenCount")):
        return None
    prompt, total = usage["promptTokenCount"], usage["totalTokenCount"]
    cached = usage.get("cachedContentTokenCount", 0)
    if type(cached) is not int or not 0 <= cached <= prompt or total < prompt:
        return None
    # Total includes both visible output and thinking. Some models omit one
    # or both breakdowns, but supplied components must fit in that total.
    components = [usage.get(key, 0) for key in ("candidatesTokenCount", "thoughtsTokenCount")]
    if any(type(count) is not int or count < 0 for count in components) or sum(components) > total - prompt:
        return None
    if usage.get("toolUsePromptTokenCount", 0) != 0:
        return None
    if gemini_cli_rates(model, prompt) is None:
        return None
    return {"input": prompt - cached, "cached": cached, "output": total - prompt}


def native_error_chunk(status: int) -> bytes:
    """Upstream diagnostic bodies can echo credentials. Send only the HTTP status."""
    error = {"code": status, "message": f"Upstream HTTP {status}", "status": f"HTTP_{status}"}
    return json.dumps({"error": error}).encode() + b"\n\n"


class _CliStream:
    """Serializes relay writes and heartbeats to the CLI socket.

    A heartbeat goes out only before the first relayed byte or right after a
    complete SSE frame, so it never lands inside a JSON payload.
    """

    def __init__(self, wfile: Any) -> None:
        self._wfile = wfile
        self._lock = threading.Lock()
        self._tail = b""

    def write(self, chunk: bytes) -> None:
        with self._lock:
            self._wfile.write(chunk)
            self._wfile.flush()
            self._tail = (self._tail + chunk)[-4:]

    def heartbeat(self) -> None:
        with self._lock:
            if len(self._tail) > 0 and not self._tail.endswith(_SSE_FRAME_ENDS):
                return
            self._wfile.write(b"\n")
            self._wfile.flush()


def target(method: str, path: str, body: dict[str, Any]) -> tuple[str, str, bool]:
    """Allow model discovery and native generation. Only the latter incurs usage."""
    url = urlsplit(path)
    match = re.fullmatch(r"/v1(?:beta)?/models(?:/([a-zA-Z0-9_.-]+)(?::([a-zA-Z]+))?)?", url.path)
    if url.scheme != "" or url.netloc != "" or match is None:
        raise ValueError
    model, action = match.groups()
    if method == "GET":
        if action is not None:
            raise ValueError
    elif action not in {"generateContent", "streamGenerateContent", "countTokens"}:
        raise ValueError
    tools = body.get("tools", [])
    if not isinstance(tools, list) or any(
        not isinstance(tool, dict) or _WEB_TOOLS.intersection(tool) for tool in tools
    ):
        raise ValueError
    billable = action in {"generateContent", "streamGenerateContent"}
    if billable and gemini_cli_rates(model, 0) is None:
        raise ValueError
    query = urlencode([(k, v) for k, v in parse_qsl(url.query) if k != "key"])
    return urlunsplit(("", "", url.path, query, "")), model or "", billable


class Relay:
    """Gemini CLI needs early headers on slow turns. Antigravity rejects heartbeat bytes."""

    def __init__(self, handler: BaseHTTPRequestHandler, early: bool, closing: threading.Event) -> None:
        self.closing = closing
        self.handler = handler
        self.early = early
        self.cli = _CliStream(handler.wfile)
        self.disconnected = threading.Event()
        self.socket: socket.socket | None = None

    def headers(self, status: int, content_type: str, retry_after: str | None = None) -> None:
        self.handler.send_response(status)
        self.handler.send_header("Content-Type", content_type)
        if retry_after is not None and retry_after.isdecimal():
            self.handler.send_header("Retry-After", retry_after)
        self.handler.send_header("Connection", "close")
        self.handler.end_headers()

    @contextmanager
    def watch(self, upstream: http.client.HTTPConnection) -> Generator[None]:
        """Close a pending Gemini call when its CLI drops the connection, even before headers."""
        if self.early:
            self.headers(200, "text/event-stream")
        done = threading.Event()

        def monitor() -> None:
            beat = time.monotonic() + HEARTBEAT_INTERVAL_S
            while not done.wait(0.05):
                try:
                    if self.closing.is_set():
                        break
                    client = self.handler.connection
                    if len(select.select([client], [], [], 0)[0]) > 0 and client.recv(1, socket.MSG_PEEK) == b"":
                        break
                    if self.early and time.monotonic() >= beat:
                        self.cli.heartbeat()
                        beat = time.monotonic() + HEARTBEAT_INTERVAL_S
                except OSError:
                    break
            if not done.is_set():
                self.disconnected.set()
                sock = self.socket if self.socket is not None else upstream.sock
                if sock is not None:
                    with suppress(OSError):
                        sock.shutdown(socket.SHUT_RDWR)

        watcher = threading.Thread(target=monitor)
        watcher.start()
        try:
            yield
        except (BrokenPipeError, ConnectionResetError):
            self.disconnected.set()
            raise
        except (OSError, http.client.HTTPException):
            if self.early and not self.disconnected.is_set():
                with suppress(OSError):
                    self.cli.write(native_error_chunk(502))
            raise
        finally:
            done.set()
            watcher.join()

    def frames(self, response: http.client.HTTPResponse) -> Generator[tuple[bytes, bytes]]:
        """Yield a parsed frame payload and its original bytes, preserving SSE framing."""
        content_type = response.headers.get_content_type()
        if not self.early:
            self.headers(response.status, content_type, response.getheader("Retry-After"))
        if response.status != 200:
            body = response.read()
            usage = None
            with suppress(json.JSONDecodeError, UnicodeDecodeError):
                error = json.loads(body)
                if isinstance(error, dict):
                    usage = error.get("usageMetadata")
            # Keep measured usage on failed calls without forwarding the raw body.
            payload = json.dumps({"usageMetadata": usage}).encode() if isinstance(usage, dict) else b""
            yield payload, native_error_chunk(response.status)
        elif content_type == "text/event-stream":
            frame: list[bytes] = []
            for line in response:
                frame.append(line)
                if line in (b"\r\n", b"\n"):
                    data = b"\n".join(row[5:].strip() for row in frame if row.startswith(b"data:"))
                    yield data, b"".join(frame)
                    frame.clear()
            if len(frame) > 0 or response.length not in (0, None):
                raise ValueError("incomplete_stream")
        else:
            data = response.read()
            yield data, data
