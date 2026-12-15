"""Exercise both HTTP boundaries locally, without credentials or a model service."""

from __future__ import annotations

import gzip
import http.client
import io
import json
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from ipaddress import IPv4Network
from pathlib import Path
from typing import Any

import pytest

from extract_bench.inference.agents.chat import MESSAGES, PATH, RESPONSES, Gateway
from extract_bench.inference.agents.ledger import reconcile
from extract_bench.inference.agents.runtime import _drain, wire_path

_MODEL = "synthetic-model"


class Vendor(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        assert self.path == "/vendor/chat"
        assert self.headers.get("X-Client") is None
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        scenario = request["messages"][0]["content"]
        if scenario == MESSAGES:
            assert self.headers["x-api-key"] == "fixture-key" and "Authorization" not in self.headers
        else:
            assert self.headers["Authorization"] == "Bearer fixture-key"
        if scenario not in (MESSAGES, RESPONSES):
            assert request["stream_options"]["include_usage"] is True
        if scenario == "limited":
            self.send_error(429)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("X-Request-ID", "provider-123")
        self.end_headers()
        if scenario in (MESSAGES, RESPONSES):
            assert "stream_options" not in request
            initial = {
                "input_tokens": 4,
                "output_tokens": 1,
                "cache_read_input_tokens": 2,
                "cache_creation_input_tokens": 3,
                "cache_creation": {"ephemeral_1h_input_tokens": 1},
            }
            final = {
                "input_tokens": 9,
                "input_tokens_details": {"cached_tokens": 2, "cache_write_tokens": 3},
                "output_tokens": 7,
            }
            chunks = (
                [
                    {"type": "message_start", "message": {"model": _MODEL, "usage": initial}},
                    {"type": "message_delta", "usage": {"output_tokens": 7}},
                    {"type": "message_stop"},
                ]
                if scenario == MESSAGES
                else [
                    {"type": "response.completed", "response": {"model": _MODEL, "usage": final}},
                ]
            )
            for chunk in chunks:
                self.wfile.write(f"event: {chunk['type']}\ndata: {json.dumps(chunk)}\n\n".encode())
            return
        if scenario == "disconnect":
            self.wfile.write(b": connected\n\n")
            assert self.server.release.wait(timeout=5)
            self.wfile.write(b": heartbeat\n\n" * 100)
        if scenario == "truncated":
            return
        if scenario == "error":
            self.wfile.write(b'data: {"error":{"message":"PRIVATE_ERROR"}}\n\n')
            return
        if scenario == "output":
            for field in ("content", "reasoning_content", "tool_calls"):
                delta = {"id": "completion-456", "choices": [{"delta": {field: "PRIVATE_DATA"}}]}
                self.wfile.write(b"data: " + json.dumps(delta).encode() + b"\n\n")
        if scenario in {"metered", "disconnect", "duplicate", "malformed"}:
            usage = {"prompt_tokens": 10, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 4}}
            if scenario == "malformed":
                usage["prompt_tokens_details"] = {"cached_tokens": 11}
            chunk = b"data: " + json.dumps({"usage": usage}).encode() + b"\n\n"
            self.wfile.write(chunk * (2 if scenario == "duplicate" else 1))
        self.wfile.write(b"data: [DONE]\n\n")


class VendorServer(HTTPServer):
    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Vendor)
        self.release = threading.Event()


@pytest.fixture
def proxy() -> Iterator[tuple[Gateway, VendorServer]]:
    with VendorServer() as vendor:

        class LocalGateway(Gateway):
            def upstream(self) -> http.client.HTTPConnection:
                return http.client.HTTPConnection("127.0.0.1", vendor.server_port, timeout=3)

        config = {
            "url": "https://example.invalid/vendor/chat",
            "key": "fixture-key",
            "model": _MODEL,
            "rates": {"input": 0.07, "cached": 0.003, "output": 0.281},
            "max_cost_usd": 994e-9,
        }
        with LocalGateway(("127.0.0.1", 0), config) as relay:
            for server in (vendor, relay):
                threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True).start()
            try:
                yield relay, vendor
            finally:
                vendor.release.set()
                relay.shutdown()
                vendor.shutdown()


def request(relay: Gateway, scenario: str, *, model: str = _MODEL, path: str = PATH) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", relay.server_port, timeout=4)
    try:
        body = {"model": model, "stream": True, "messages": [{"role": "user", "content": scenario}]}
        conn.request("POST", path, json.dumps(body), {"Authorization": "Bearer fake", "X-Client": "untrusted"})
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def events(capsys: pytest.CaptureFixture[str]) -> list[dict[str, Any]]:
    raw = capsys.readouterr().out
    assert "PRIVATE_" not in raw and "fixture-key" not in raw
    return [json.loads(line) for line in raw.splitlines()]


def test_wrong_network_cannot_consume_another_attempts_budget(
    proxy: tuple[Gateway, VendorServer],
    capsys: pytest.CaptureFixture[str],
) -> None:
    relay, _ = proxy
    relay.clients = IPv4Network("192.0.2.0/24")
    with pytest.raises((ConnectionError, http.client.RemoteDisconnected)):
        request(relay, "metered")
    assert events(capsys) == []


def test_only_fixed_route_and_model_are_billed_once_at_cached_rates(
    proxy: tuple[Gateway, VendorServer],
    capsys: pytest.CaptureFixture[str],
) -> None:
    relay, _ = proxy
    assert request(relay, "metered", model="wrong")[0] == 400
    assert request(relay, "metered", path="/other")[0] == 400
    assert request(relay, "limited")[0] == 429
    assert b"[DONE]" in request(relay, "metered")[1]
    assert request(relay, "metered")[0] == 402
    rows = events(capsys)
    audit = reconcile(rows, 994e-9)
    assert audit["requests"] == 2 and audit["http_429"] == 1 and audit["complete"]
    assert rows[-2]["tokens"] == {"input": 6, "cached": 4, "output": 2}
    assert rows[-1]["provider_request_id"] == "provider-123"
    assert reconcile(rows, 2e-6)["agreement"] is False
    assert not reconcile(rows[:-1], 994e-9)["complete"]


@pytest.mark.parametrize(
    ("scenario", "reason"),
    [
        ("empty", "empty_without_usage"),
        ("output", "output_without_usage"),
        ("error", "upstream_event_error"),
        ("truncated", "incomplete_stream"),
        ("malformed", "invalid_counters"),
        ("duplicate", "invalid_or_duplicate_usage"),
    ],
)
def test_incomplete_request_cannot_hide_in_matching_total(
    proxy: tuple[Gateway, VendorServer],
    capsys: pytest.CaptureFixture[str],
    scenario: str,
    reason: str,
) -> None:
    relay, _ = proxy
    _, data = request(relay, scenario)
    assert request(relay, "metered")[0] == 402
    rows = events(capsys)
    end = next(row for row in rows if row["phase"] == "end")
    assert end["reason"] == reason
    assert end["stream"]["done"] == (scenario in {"empty", "output"})
    assert (b"[DONE]" in data) == end["stream"]["done"]
    if scenario == "output":
        for key in ("content_deltas", "reasoning_deltas", "tool_deltas"):
            assert end["stream"][key] == 1
    expected = 994e-9 if scenario == "duplicate" else None
    audit = reconcile(rows, expected)
    assert audit["observed_usd"] == expected and audit["unresolved"] == 1 and not audit["complete"]


def test_disconnect_before_usage_still_stops_at_limit(proxy: tuple[Gateway, VendorServer]) -> None:
    relay, vendor = proxy
    conn = http.client.HTTPConnection("127.0.0.1", relay.server_port, timeout=4)
    body = {"model": _MODEL, "stream": True, "messages": [{"role": "user", "content": "disconnect"}]}
    conn.request("POST", PATH, json.dumps(body))
    assert conn.sock is not None
    sock = conn.sock
    with conn.getresponse() as response:
        assert response.readline() == b": connected\n"
        sock.shutdown(socket.SHUT_RDWR)
    vendor.release.set()
    assert relay.stopped.wait(timeout=5)


@pytest.mark.parametrize("route", [MESSAGES, RESPONSES])
def test_native_stream_prices_cached_writes_and_final_output_once(
    proxy: tuple[Gateway, VendorServer],
    capsys: pytest.CaptureFixture[str],
    route: str,
) -> None:
    gateway, _ = proxy
    gateway.route = route
    gateway.rates = {"input": 2, "cached": 1, "write": 3, "write_hour": 4, "output": 10}
    if route == RESPONSES:
        gateway.threshold = 8
    status, body = request(gateway, route, path=route)
    assert status == 200 and b"[DONE]" not in body
    assert (b"message_stop" if route == MESSAGES else b"response.completed") in body
    audit = reconcile(events(capsys), None)
    assert audit["complete"] and audit["cli_usd"] is None
    # Four uncached, two hits, three writes, seven generated. Only Responses crosses its session tier.
    expected = (8 + 2 + 6 + 4 + 70) if route == MESSAGES else (2 * (8 + 2 + 9) + 105)
    assert audit["observed_usd"] == pytest.approx(expected / 1_000_000)


def test_muse_tier_depends_on_one_request_including_cache_hits(
    proxy: tuple[Gateway, VendorServer],
    capsys: pytest.CaptureFixture[str],
) -> None:
    gateway, _ = proxy
    gateway.route = RESPONSES
    gateway.limit = None
    gateway.rates = {"input": 2, "cached": 1, "write": 2, "output": 10}
    premium = {key: rate * 3 for key, rate in gateway.rates.items()}
    gateway.request_tier = (9, premium)
    for _ in range(2):
        assert request(gateway, RESPONSES, path=RESPONSES)[0] == 200
    normal = (7 * 2 + 2 + 7 * 10) / 1e6
    assert reconcile(events(capsys), None)["observed_usd"] == pytest.approx(2 * normal)
    gateway.request_tier = (8, premium)
    assert request(gateway, RESPONSES, path=RESPONSES)[0] == 200
    assert reconcile(events(capsys), None)["observed_usd"] == pytest.approx(3 * normal)


def test_unmetered_output_has_private_trace_and_independent_timeline(
    proxy: tuple[Gateway, VendorServer],
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    relay, _ = proxy
    wire = io.BytesIO()
    relay.wire = wire
    request(relay, "output")
    journal = tmp_path / "attempt.requests.jsonl"
    _drain(io.BytesIO(wire.getvalue() + capsys.readouterr().out.encode()), journal)
    metadata = journal.read_bytes()
    assert b"PRIVATE_DATA" not in metadata
    end = json.loads(metadata.splitlines()[-1])
    path = wire_path(journal)
    assert path.stat().st_mode & 0o077 == 0
    traffic = gzip.decompress(path.read_bytes())
    assert b"fixture-key" not in traffic and b"Bearer fake" not in traffic
    frames = [json.loads(line) for line in traffic.splitlines()]
    assert {row["request_id"] for row in frames} == {end["request_id"]}
    assert frames[0]["body"]["stream_options"]["include_usage"] is True
    assert frames[1]["body"]["choices"][0]["delta"]["content"] == "PRIVATE_DATA"
    assert frames[-1]["body"] == "[DONE]"
    assert end["headers_ms"] <= end["first_event_ms"] <= end["first_output_ms"] == frames[1]["elapsed_ms"]
    assert frames[1]["elapsed_ms"] <= frames[-1]["elapsed_ms"] <= end["elapsed_ms"]


def test_codex_translator_captures_translated_upstream_body_and_timing(tmp_path: Path) -> None:
    pytest.importorskip("openai")
    from extract_bench.inference.providers.extract.codex_deepseek_extract import _DeepSeekResponsesProxy

    class Completion(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"id":"mock","choices":[{"message":{"role":"assistant","content":"hello"}}]}')

    with HTTPServer(("127.0.0.1", 0), Completion) as server:
        threading.Thread(target=server.handle_request, daemon=True).start()
        proxy = _DeepSeekResponsesProxy(
            api_key="fixture-key",
            base_url=f"http://127.0.0.1:{server.server_port}",
            model=_MODEL,
            pricing=(0, 0, 0),
            timeout_s=5,
            max_tokens=None,
            thinking_type="enabled",
        )
        proxy.trace_dir = tmp_path
        proxy._call_deepseek({"input": "test"})
    (path,) = tmp_path.glob("*.wire.jsonl.gz")
    data = gzip.decompress(path.read_bytes())
    assert b"fixture-key" not in data
    row = json.loads(data)
    assert row["request"]["messages"][0]["content"] == "test"
    assert row["request"]["thinking"]["type"] == "enabled"
    assert row["response"]["choices"][0]["message"]["content"] == "hello"
    assert row["headers_ms"] <= row["elapsed_ms"]
