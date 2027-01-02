"""Native Gemini and Antigravity over the same gateway used by the Docker listener."""

from __future__ import annotations

import gzip
import json
import socket
import ssl
import subprocess
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest

pytest.importorskip("httpx")

import httpx

from extract_bench.inference.agents import gemini
from extract_bench.inference.agents.chat import Gateway
from extract_bench.inference.agents.ledger import journal_bill
from extract_bench.inference.agents.runtime import PricePlan, stream_proxy, wire_path

_MODEL = "gemini-4-argon"
_PATH = "/v1beta/models/" + _MODEL
_STREAM = _PATH + ":streamGenerateContent?alt=sse"
Vendor = Callable[..., str]


def frame(total: int = 1200) -> bytes:
    payload = {
        "candidates": [{"content": {"parts": [{"text": "évidence"}]}}],
        "usageMetadata": {"promptTokenCount": 1000, "totalTokenCount": total, "cachedContentTokenCount": 400},
    }
    return ("data: " + json.dumps(payload, ensure_ascii=False) + "\r\n\r\n").encode()


def recorder(local_proxy: Any, url: str, journal: Path, *, early: bool = True) -> Any:
    proxy = stream_proxy(
        url + "/genai/",
        "configured-key",
        _MODEL,
        PricePlan({}),
        gemini={"early_headers": early},
    )
    return local_proxy(proxy, journal)


def begin(request: BaseHTTPRequestHandler) -> dict[str, Any]:
    payload = json.loads(request.rfile.read(int(request.headers["content-length"])))
    request.send_response(200)
    request.send_header("Content-Type", "text/event-stream")
    request.send_header("x-bf-request-id", "gateway-id")
    request.end_headers()
    return payload


def test_metadata_get_does_not_require_json_or_count_as_inference(
    tmp_path: Path, local_proxy: Any, vendor_url: Vendor
) -> None:
    paths = []

    def vendor(request: BaseHTTPRequestHandler) -> None:
        paths.append(request.path)
        request.send_response(200)
        request.send_header("Content-Type", "application/json")
        request.end_headers()
        request.wfile.write(b'{"models":[]}')

    journal = tmp_path / "attempt"
    with recorder(local_proxy, vendor_url(vendor), journal) as base, httpx.Client(trust_env=False) as client:
        assert client.get(base + "/v1beta/models?key=placeholder").json() == {"models": []}
        for tool in ("googleSearch", "google_search_retrieval", "urlContext"):
            assert client.post(base + _STREAM, json={"tools": [{tool: {}}]}).status_code == 400
    assert paths == ["/genai/v1beta/models"]
    assert journal_bill(journal, None, complete=False)["requests"] == 0


def test_neon_and_flash_helpers_are_billed_at_their_own_rates(
    tmp_path: Path, local_proxy: Any, vendor_url: Vendor
) -> None:
    def vendor(request: BaseHTTPRequestHandler) -> None:
        begin(request)
        request.wfile.write(frame())

    journal = tmp_path / "attempt"
    with (
        recorder(local_proxy, vendor_url(vendor), journal, early=False) as base,
        httpx.Client(trust_env=False) as client,
    ):
        for model in ("gemini-4-neon-high", "gemini-3.1-flash-lite-preview", "gemini-3.8-flash"):
            response = client.post(f"{base}/v1beta/models/{model}:streamGenerateContent?alt=sse", json={})
            response.raise_for_status()
    audit = journal_bill(journal, None, complete=False)
    assert audit["complete"] and audit["requests"] == 3
    # Each call has 600 uncached input, 400 cached and 200 output tokens.
    assert audit["observed_usd"] == pytest.approx(0.00486 + 0.00046 + 0.00246)


def test_gemini_partial_usage_survives_restart_and_final_update_is_charged_once(
    tmp_path: Path, local_proxy: Any, vendor_url: Vendor
) -> None:
    release = threading.Event()
    received = []

    def vendor(request: BaseHTTPRequestHandler) -> None:
        received.append((request.path, request.headers, begin(request)))
        for byte in frame():
            request.wfile.write(bytes([byte]))
        assert release.wait(6)
        request.wfile.write(frame(1300))

    payload = {"contents": [{"parts": [{"inlineData": {"mimeType": "application/pdf", "data": "Zm9v"}}]}]}
    journal = tmp_path / "attempt"
    with (
        recorder(local_proxy, vendor_url(vendor), journal) as base,
        httpx.Client(trust_env=False) as client,
    ):
        with client.stream("POST", base + _STREAM, json=payload, headers={"authorization": "user-secret"}) as response:
            chunks = response.iter_bytes()
            try:
                first = next(chunks)
                audit = journal_bill(journal, None, complete=False)
                assert audit["observed_usd"] == pytest.approx(0.00648) and not audit["complete"]
            finally:
                release.set()
            assert first + b"".join(chunks) == frame() + frame(1300)
    audit = journal_bill(journal, None, complete=False)
    assert audit["observed_usd"] == pytest.approx(0.00848) and audit["complete"]
    override = PricePlan({"input": 100, "cached": 100, "output": 100})
    replay = journal_bill(journal, None, complete=False, reprice=override)
    assert replay["observed_usd"] == pytest.approx(0.13)
    ((path, headers, body),) = received
    assert path == "/genai" + _STREAM and body == payload
    assert headers["x-goog-api-key"] == "configured-key" and "authorization" not in headers
    end = json.loads(journal.read_text(encoding="utf-8").splitlines()[-1])
    assert headers["x-bf-lh-bench-request-id"] == end["request_id"]
    assert end["provider_request_id"] == "gateway-id" and end["first_output_ms"] >= end["headers_ms"]
    with gzip.open(wire_path(journal), "rt", encoding="utf-8") as wire:
        assert [json.loads(line)["kind"] for line in wire] == ["request", "event", "event"]


@pytest.mark.parametrize("early", [False, True])
def test_heartbeat_reaches_gemini_before_headers_but_never_corrupts_agy(
    tmp_path: Path,
    local_proxy: Any,
    vendor_url: Vendor,
    monkeypatch: pytest.MonkeyPatch,
    early: bool,
) -> None:
    monkeypatch.setattr(gemini, "HEARTBEAT_INTERVAL_S", 0.01)
    release = threading.Event()

    def vendor(request: BaseHTTPRequestHandler) -> None:
        if early:
            assert release.wait(4)
        else:
            release.wait(0.15)
        begin(request)
        request.wfile.write(frame())

    with (
        recorder(local_proxy, vendor_url(vendor), tmp_path / "attempt", early=early) as base,
        httpx.Client(trust_env=False) as client,
    ):
        with client.stream("POST", base + _STREAM, json={}) as response:
            chunks = response.iter_bytes()
            first = next(chunks)
            release.set()
            if early:
                assert first.strip() == b""
                assert b"".join(chunks).lstrip() == frame()
            else:
                assert first + b"".join(chunks) == frame()


@pytest.mark.parametrize("status", [429, 413])
def test_error_after_early_headers_keeps_native_status_and_unknown_cost(
    tmp_path: Path,
    local_proxy: Any,
    vendor_url: Vendor,
    status: int,
) -> None:
    def vendor(request: BaseHTTPRequestHandler) -> None:
        request.rfile.read(int(request.headers["content-length"]))
        request.send_response(status)
        request.end_headers()
        request.wfile.write(b'{"error":{"message":"configured-key"}}')

    journal = tmp_path / "attempt"
    with recorder(local_proxy, vendor_url(vendor), journal) as base, httpx.Client(trust_env=False) as client:
        error = client.post(base + _STREAM, json={}).json()["error"]
        assert error["code"] == status and "configured-key" not in error["message"]
        if status != 429:
            assert client.post(base + _STREAM, json={}).status_code == 409
    audit = journal_bill(journal, None, complete=False)
    assert audit["observed_usd"] is None and not audit["complete"]


def test_error_after_usage_retains_subtotal_across_retry(tmp_path: Path, local_proxy: Any, vendor_url: Vendor) -> None:
    calls = []

    def vendor(request: BaseHTTPRequestHandler) -> None:
        calls.append(begin(request))
        if len(calls) == 1:
            request.wfile.write(frame() + b'data: {"error":{"code":500}}\n\n')
        else:
            request.wfile.write(frame(1300))

    journal = tmp_path / "attempt"
    with recorder(local_proxy, vendor_url(vendor), journal) as base, httpx.Client(trust_env=False) as client:
        assert b"error" in client.post(base + _STREAM, json={}).content
        assert client.post(base + _STREAM, json={}).content == frame(1300)
    audit = journal_bill(journal, None, complete=False)
    assert audit["requests"] == 2 and not audit["complete"] and audit["observed_usd"] == pytest.approx(0.01496)


@pytest.mark.parametrize("stage", ["headers", "body", "cancel"])
@pytest.mark.parametrize("tls", [False, True])
def test_disconnect_and_cancellation_close_pending_upstream_without_losing_progress(
    tmp_path: Path,
    local_proxy: Any,
    vendor_url: Vendor,
    stage: str,
    tls: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered, disconnected = threading.Event(), threading.Event()

    def vendor(request: BaseHTTPRequestHandler) -> None:
        if stage != "headers":
            begin(request)
            request.wfile.write(frame())
        else:
            request.rfile.read(int(request.headers["content-length"]))
        entered.set()
        if request.connection.recv(1) == b"":
            disconnected.set()

    context = None
    if tls:
        cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
        # Strict X.509 verification requires explicit certificate constraints.
        config = tmp_path / "openssl.cnf"
        config.write_text(
            "[req]\ndistinguished_name=dn\nx509_extensions=extensions\n[dn]\n[extensions]\n"
            "basicConstraints=critical,CA:FALSE\nsubjectAltName=IP:127.0.0.1\n"
            "subjectKeyIdentifier=hash\nauthorityKeyIdentifier=keyid:always\n"
            "keyUsage=critical,digitalSignature,keyEncipherment\nextendedKeyUsage=serverAuth\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-config",
                str(config),
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-keyout",
                str(key),
                "-out",
                str(cert),
                "-subj",
                "/CN=localhost",
                "-days",
                "1",
            ],
            check=True,
            capture_output=True,
            timeout=15,
        )
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(cert, key)
        original = Gateway.upstream

        def connect(gateway: Gateway) -> Any:
            gateway.tls.load_verify_locations(cafile=str(cert))
            return original(gateway)

        monkeypatch.setattr(Gateway, "upstream", connect)

    journal = tmp_path / "attempt"
    with recorder(local_proxy, vendor_url(vendor, context), journal) as base:
        client = socket.create_connection(("127.0.0.1", urlsplit(base).port), timeout=4)
        client.sendall(f"POST {_STREAM} HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{{}}".encode())
        assert entered.wait(4)
        if stage != "headers":
            data = b""
            while frame() not in data:
                chunk = client.recv(4096)
                assert len(chunk) > 0
                data += chunk
        if stage != "cancel":
            client.close()
            assert disconnected.wait(4)
    client.close()
    assert disconnected.wait(4)
    audit = journal_bill(journal, None, complete=False)
    assert not audit["complete"]
    if stage != "headers":
        assert audit["observed_usd"] == pytest.approx(0.00648)


@pytest.mark.parametrize("status", [200, 503])
def test_truncated_or_failed_google_call_preserves_only_known_usage(
    tmp_path: Path,
    local_proxy: Any,
    vendor_url: Vendor,
    status: int,
) -> None:
    def vendor(request: BaseHTTPRequestHandler) -> None:
        request.rfile.read(int(request.headers["content-length"]))
        request.send_response(status)
        if status == 200:
            body = frame()
            request.send_header("Content-Type", "text/event-stream")
            request.send_header("Content-Length", str(len(body) + 600))
        else:
            request.send_header("Retry-After", "45")
            body = (
                b'{"error":{"message":"configured-key"},'
                b'"usageMetadata":{"promptTokenCount":1000,"totalTokenCount":1200}}'
            )
        request.end_headers()
        request.wfile.write(body)

    journal = tmp_path / "attempt"
    with (
        recorder(local_proxy, vendor_url(vendor), journal, early=False) as base,
        httpx.Client(trust_env=False) as client,
    ):
        response = client.post(base + _STREAM, json={})
        assert response.status_code == status and b"configured-key" not in response.content
        if status == 503:
            assert response.headers["Retry-After"] == "45"
    audit = journal_bill(journal, None, complete=False)
    assert audit["observed_usd"] == pytest.approx(0.00648 if status == 200 else 0.008)
    assert not audit["complete"]


@pytest.mark.parametrize(
    "usage",
    [
        {"candidatesTokenCount": 500},
        {"promptTokenCount": 1000, "totalTokenCount": 1000, "candidatesTokenCount": 500},
        {"promptTokenCount": 1000, "totalTokenCount": 1300, "candidatesTokenCount": 250, "thoughtsTokenCount": 51},
        {"promptTokenCount": 0, "totalTokenCount": 0},
    ],
)
def test_late_invalid_counters_do_not_settle_an_earlier_subtotal(
    tmp_path: Path, local_proxy: Any, vendor_url: Vendor, usage: dict[str, int]
) -> None:
    def vendor(request: BaseHTTPRequestHandler) -> None:
        begin(request)
        last = json.dumps({"usageMetadata": usage}).encode()
        request.wfile.write(frame() + b"data: " + last + b"\n\n")

    journal = tmp_path / "attempt"
    with recorder(local_proxy, vendor_url(vendor), journal) as base, httpx.Client(trust_env=False) as client:
        client.post(base + _STREAM, json={})
        assert client.post(base + _STREAM, json={}).status_code == 409
    audit = journal_bill(journal, None, complete=False)
    assert audit["observed_usd"] == pytest.approx(0.00648)
    assert not audit["complete"]
