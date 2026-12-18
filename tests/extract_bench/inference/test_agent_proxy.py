"""Exercise both HTTP boundaries locally, without credentials or a model service."""

from __future__ import annotations

import gzip
import http.client
import io
import json
import socket
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Network
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from extract_bench.inference.agents import chat
from extract_bench.inference.agents.chat import MESSAGES, PATH, RESPONSES, Gateway
from extract_bench.inference.agents.ledger import reconcile
from extract_bench.inference.agents.runtime import _drain, wire_path

_MODEL = "synthetic-model"


class Vendor(BaseHTTPRequestHandler):
    server: VendorServer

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
        if scenario.startswith("keep_alive"):
            self.server.calls.append(self.client_address)
            if scenario == "keep_alive_parallel":
                self.server.overlap.wait(timeout=3)
            if scenario == "keep_alive_drop":
                self.close_connection = True
                return
            self.protocol_version = "HTTP/1.1"
            self.close_connection = False
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            chunk = b'data: {"usage":{"prompt_tokens":10,"completion_tokens":2}}\n\ndata: [DONE]\n\n'
            self.wfile.write(b"%x\r\n" % len(chunk) + chunk + b"\r\n0\r\n\r\n")
            if scenario == "keep_alive_retire":
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_WR)
                self.server.retired.set()
            return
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
            chunks: list[dict[str, Any]] = (
                [
                    {"type": "message_start", "message": {"model": _MODEL, "usage": initial}},
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "end_turn"},
                        "usage": {"output_tokens": 7, "cache_read_input_tokens": None},
                    },
                    {"type": "message_stop"},
                ]
                if scenario == MESSAGES
                else [
                    {"type": "response.completed", "response": {"model": _MODEL, "usage": final}},
                ]
            )
            if scenario == MESSAGES and request["model"] in {"interrupted", "partial"}:
                chunks[0]["message"]["model"] = request["model"]
                if request["model"] == "partial":
                    chunks[1]["delta"] = {}
                chunks.pop()
            if scenario == RESPONSES and request["model"] == "failed":
                chunks[0]["type"] = "response.failed"
                chunks[0]["response"]["model"] = "failed"
            if scenario == RESPONSES and request["model"] == "gpt-5.4":
                chunks[0]["response"]["model"] = "gpt-5.4-2026-03-05"
            for event in chunks:
                self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())
            return
        if scenario == "disconnect":
            self.wfile.write(b": connected\n\n")
            assert self.server.release.wait(timeout=5)
            self.wfile.write(b": heartbeat\n\n" * 100)
        if scenario == "truncated":
            return
        if scenario in {"output", "error", "echo_key"}:
            for field in ("content", "reasoning_content", "tool_calls"):
                delta = {"id": "completion-456", "choices": [{"delta": {field: "PRIVATE_DATA"}}]}
                self.wfile.write(b"data: " + json.dumps(delta).encode() + b"\n\n")
        if scenario == "error":
            self.wfile.write(b'data: {"error":{"message":"PRIVATE_ERROR"}}\n\n')
            return
        if scenario == "echo_key":
            self.wfile.write(b'data: {"error":{"message":"fixture\\u002dkey"}}\n\n')
            return
        if scenario in {"metered", "disconnect", "duplicate", "malformed"}:
            usage = {"prompt_tokens": 10, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 4}}
            if scenario == "malformed":
                usage["prompt_tokens_details"] = {"cached_tokens": 11}
            chunk = b"data: " + json.dumps({"usage": usage}).encode() + b"\n\n"
            self.wfile.write(chunk * (2 if scenario == "duplicate" else 1))
        self.wfile.write(b"data: [DONE]\n\n")


class VendorServer(ThreadingHTTPServer):
    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), Vendor)
        self.release = threading.Event()
        self.retired = threading.Event()
        self.overlap = threading.Barrier(2)
        self.calls: list[tuple[str, int]] = []


@pytest.fixture
def proxy() -> Iterator[tuple[Gateway, VendorServer]]:
    with VendorServer() as vendor:

        class LocalGateway(Gateway):
            def upstream(self) -> http.client.HTTPConnection:
                return http.client.HTTPConnection("127.0.0.1", vendor.server_port, timeout=3)

        config = {
            "remaining_s": 900,
            "url": "https://example.invalid/vendor/chat",
            "key": "fixture-key",
            "model": _MODEL,
            "rates": {"input": 0.07, "cached": 0.003, "output": 0.281},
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


def request(
    relay: Gateway, scenario: str, *, model: str = _MODEL, path: str = PATH, **options: Any
) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", relay.server_port, timeout=4)
    try:
        body = {"model": model, "stream": True, "messages": [{"role": "user", "content": scenario}], **options}
        conn.request("POST", path, json.dumps(body), {"Authorization": "Bearer fake", "X-Client": "untrusted"})
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def events(capsys: pytest.CaptureFixture[str]) -> list[dict[str, Any]]:
    raw = capsys.readouterr().out
    assert "PRIVATE_" not in raw and "fixture-key" not in raw
    return [json.loads(line) for line in raw.splitlines()]


@pytest.mark.parametrize(
    ("route", "options"),
    [
        (RESPONSES, {"tools": [{"type": "web_search"}]}),
        (RESPONSES, {"tools": [{"type": "web_search_preview_2025_03_11"}]}),
        (MESSAGES, {"tools": [{"type": "web_fetch_20250910", "name": "web_fetch"}]}),
        (MESSAGES, {"tools": [{"type": "web_search_20250305", "name": "search"}]}),
        (RESPONSES, {"tools": [{"type": "namespace", "name": "muse", "tools": [{"name": "web_search"}]}]}),
        (PATH, {"web_search_options": {}}),
        (PATH, {"tools": [{"type": "function", "function": {"name": "WebSearch"}}]}),
    ],
)
def test_web_requests_never_reach_the_vendor(
    proxy: tuple[Gateway, VendorServer],
    route: str,
    options: dict[str, Any],
    capsys: pytest.CaptureFixture[str],
) -> None:
    relay, _ = proxy
    relay.route = route
    assert request(relay, "metered", path=route, **options)[0] == 400
    assert events(capsys) == []
    assert not relay.stopped.is_set()


def test_local_tool_search_is_still_available(proxy: tuple[Gateway, VendorServer]) -> None:
    relay, _ = proxy
    tools = [{"type": "function", "function": {"name": "ToolSearch"}}]
    assert request(relay, "metered", tools=tools)[0] == 200


def test_wrong_network_cannot_use_another_attempts_listener(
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
    assert request(relay, "metered")[0] == 409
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


def test_disconnect_before_usage_still_bills_the_drained_response(
    proxy: tuple[Gateway, VendorServer],
    capsys: pytest.CaptureFixture[str],
) -> None:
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
    relay.shutdown()
    relay.server_close()
    audit = reconcile(events(capsys), None)
    assert audit["observed_usd"] == pytest.approx(994e-9) and audit["complete"]


@pytest.mark.parametrize("route", [MESSAGES, RESPONSES])
def test_native_stream_prices_cached_writes_and_final_output_once(
    proxy: tuple[Gateway, VendorServer],
    capsys: pytest.CaptureFixture[str],
    route: str,
) -> None:
    gateway, _ = proxy
    gateway.route = route
    gateway.meter.plan = replace(
        gateway.meter.plan, rates={"input": 2, "cached": 1, "write": 3, "write_hour": 4, "output": 10}
    )
    if route == RESPONSES:
        gateway.meter.plan = replace(gateway.meter.plan, session_threshold=8)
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
    gateway.meter.plan = replace(gateway.meter.plan, rates={"input": 2, "cached": 1, "write": 2, "output": 10})
    premium = {key: rate * 3 for key, rate in gateway.meter.plan.rates.items()}
    gateway.meter.plan = replace(gateway.meter.plan, request_tier=(9, premium))
    for _ in range(2):
        assert request(gateway, RESPONSES, path=RESPONSES)[0] == 200
    normal = (7 * 2 + 2 + 7 * 10) / 1e6
    assert reconcile(events(capsys), None)["observed_usd"] == pytest.approx(2 * normal)
    gateway.meter.plan = replace(gateway.meter.plan, request_tier=(8, premium))
    assert request(gateway, RESPONSES, path=RESPONSES)[0] == 200
    assert reconcile(events(capsys), None)["observed_usd"] == pytest.approx(3 * normal)


@pytest.mark.parametrize(
    ("scenario", "last_frame"),
    [("output", "[DONE]"), ("error", {"error": {"message": "PRIVATE_ERROR"}}), ("echo_key", {"redacted": True})],
)
def test_unmetered_output_has_private_trace_and_independent_timeline(
    scenario: str,
    last_frame: object,
    proxy: tuple[Gateway, VendorServer],
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    relay, _ = proxy
    wire = io.BytesIO()
    relay.wire = wire
    _, body = request(relay, scenario)
    assert b"PRIVATE_ERROR" not in body and b"fixture" not in body
    journal = tmp_path / "attempt.requests.jsonl"
    _drain(io.BytesIO(wire.getvalue() + capsys.readouterr().out.encode()), journal)
    metadata = journal.read_bytes()
    assert b"PRIVATE_" not in metadata and b"fixture" not in metadata
    end = json.loads(metadata.splitlines()[-1])
    path = wire_path(journal)
    assert path.stat().st_mode & 0o077 == 0
    traffic = gzip.decompress(path.read_bytes())
    assert b"fixture-key" not in traffic and b"Bearer fake" not in traffic
    frames = [json.loads(line) for line in traffic.splitlines()]
    assert {row["request_id"] for row in frames} == {end["request_id"]}
    assert frames[0]["body"]["stream_options"]["include_usage"] is True
    assert frames[1]["body"]["choices"][0]["delta"]["content"] == "PRIVATE_DATA"
    assert frames[-1]["body"] == last_frame
    assert end["headers_ms"] <= end["first_event_ms"] <= end["first_output_ms"] == frames[1]["elapsed_ms"]
    assert frames[1]["elapsed_ms"] <= frames[-1]["elapsed_ms"] <= end["elapsed_ms"]


def test_keep_alive_reuses_drained_stream_and_replaces_idle_eof(
    proxy: tuple[Gateway, VendorServer],
    capsys: pytest.CaptureFixture[str],
) -> None:
    relay, vendor = proxy
    for scenario in ("keep_alive", "keep_alive_retire", "keep_alive"):
        assert b"[DONE]" in request(relay, scenario)[1]
        if scenario == "keep_alive_retire":
            assert vendor.retired.wait(timeout=3)
    first, second, third = vendor.calls
    assert first == second and second != third
    rows = events(capsys)
    assert [r["connection_reused"] for r in rows if r["phase"] == "start"] == [False, True, False]
    assert reconcile(rows, None)["complete"]


def test_keep_alive_lost_response_never_replays_paid_post(
    proxy: tuple[Gateway, VendorServer],
    capsys: pytest.CaptureFixture[str],
) -> None:
    relay, vendor = proxy
    request(relay, "keep_alive")
    with pytest.raises(http.client.RemoteDisconnected):
        request(relay, "keep_alive_drop")
    assert request(relay, "keep_alive")[0] == 409
    assert vendor.calls == [vendor.calls[0]] * 2
    assert reconcile(events(capsys), None)["unresolved"] == 1


def test_keep_alive_parallel_calls_get_distinct_sockets(
    proxy: tuple[Gateway, VendorServer],
    capsys: pytest.CaptureFixture[str],
) -> None:
    relay, vendor = proxy
    request(relay, "keep_alive")
    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = [pool.submit(request, relay, "keep_alive_parallel") for _ in range(2)]
        for call in calls:
            assert b"[DONE]" in call.result()[1]
    warm, first, second = vendor.calls
    assert warm in (first, second) and first != second
    assert reconcile(events(capsys), 3 * 1.262e-6)["agreement"]


def test_new_and_reused_sockets_share_one_document_deadline(
    proxy: tuple[Gateway, VendorServer],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    relay, vendor = proxy
    now = relay.deadline - 600
    monkeypatch.setattr(chat, "time", SimpleNamespace(monotonic=lambda: now))
    fresh = relay.acquire()
    assert fresh is not None and fresh.timeout == 600
    fresh.close()
    assert b"[DONE]" in request(relay, "keep_alive")[1]

    now += 575
    conn = relay.acquire()
    assert conn is not None and conn.sock is not None
    try:
        assert conn.sock.gettimeout() == 25
    finally:
        conn.close()

    now += 25
    assert request(relay, "keep_alive")[0] == 504
    assert len(vendor.calls) == 1


def test_codex_long_context_requires_one_long_prompt_and_then_prices_the_full_session(
    proxy: tuple[Gateway, VendorServer],
    capsys: pytest.CaptureFixture[str],
) -> None:
    gateway, _ = proxy
    gateway.route = RESPONSES
    gateway.meter.plan = replace(gateway.meter.plan, session_threshold=9)
    gateway.meter.plan = replace(gateway.meter.plan, rates={"input": 2, "cached": 1, "write": 3, "output": 10})
    for _ in range(2):
        assert request(gateway, RESPONSES, path=RESPONSES)[0] == 200
    short = events(capsys)
    assert not reconcile(short, None)["session_uplift"]
    assert reconcile(short, None)["observed_usd"] == pytest.approx(2 * 89 / 1e6)
    gateway.meter.plan = replace(gateway.meter.plan, session_threshold=8)
    assert request(gateway, RESPONSES, path=RESPONSES)[0] == 200
    audit = reconcile(short + events(capsys), None)
    assert audit["session_uplift"] and audit["observed_usd"] == pytest.approx(3 * 143 / 1e6)


def test_responses_recognizes_only_the_configured_models_snapshot(
    proxy: tuple[Gateway, VendorServer],
    capsys: pytest.CaptureFixture[str],
) -> None:
    gateway, _ = proxy
    gateway.route = RESPONSES
    gateway.model = "gpt-5.4"
    gateway.meter.plan = replace(gateway.meter.plan, rates={"input": 2, "cached": 1, "write": 3, "output": 10})
    assert request(gateway, RESPONSES, path=RESPONSES, model="gpt-5.4-2026-03-05")[0] == 400
    _, body = request(gateway, RESPONSES, path=RESPONSES, model=gateway.model)
    assert b"response.completed" in body
    assert reconcile(events(capsys), None)["complete"]
    with pytest.raises(chat.StreamError, match="unexpected_model"):
        chat.Stream().native(
            RESPONSES,
            {"type": "response.completed", "response": {"model": "gpt-5.4-mini"}},
            gateway.model,
        )


@pytest.mark.parametrize("model", ["interrupted", "partial"])
def test_claude_usage_survives_missing_stop_without_claiming_complete_coverage(
    model: str,
    proxy: tuple[Gateway, VendorServer],
    capsys: pytest.CaptureFixture[str],
) -> None:
    gateway, _ = proxy
    gateway.route = MESSAGES
    gateway.model = model
    gateway.meter.plan = replace(
        gateway.meter.plan, rates={"input": 2, "cached": 1, "write": 3, "write_hour": 4, "output": 10}
    )
    request(gateway, MESSAGES, path=MESSAGES, model=gateway.model)
    audit = reconcile(events(capsys), None)
    assert audit["observed_usd"] == pytest.approx(90 / 1e6)
    assert not audit["complete"] and audit["unresolved"] == 1
    assert gateway.stopped.is_set()


def test_failed_response_retains_known_charge_without_claiming_success(
    proxy: tuple[Gateway, VendorServer],
    capsys: pytest.CaptureFixture[str],
) -> None:
    gateway, _ = proxy
    gateway.route = RESPONSES
    gateway.model = "failed"
    gateway.meter.plan = replace(gateway.meter.plan, rates={"input": 2, "cached": 1, "write": 3, "output": 10})
    request(gateway, RESPONSES, path=RESPONSES, model="failed")
    audit = reconcile(events(capsys), None)
    assert audit["observed_usd"] == pytest.approx(89e-6) and not audit["complete"]
