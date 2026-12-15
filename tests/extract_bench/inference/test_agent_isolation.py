"""Run the isolation contract with EXTRACT_BENCH_TEST_IMAGE set to a local agent image."""

import json
import os
import threading
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import pytest

from extract_bench.inference.agents import runtime
from extract_bench.inference.agents.ledger import record_agent_cost
from extract_bench.inference.agents.runtime import IsolatedAgent, Proxy
from extract_bench.inference.cost_accounting import AttemptCost, summarize_attempts
from extract_bench.inference.events import bind_provider_event_sink
from extract_bench.inference.providers.base import ProviderConfigError


@pytest.mark.parametrize(
    ("reported", "complete", "agreement"),
    [(None, False, None), (0.01, False, None), (0.05, True, False), (0.025, True, True)],
)
def test_harness_cannot_veto_or_double_a_metered_bill(
    tmp_path: Path, reported: float | None, complete: bool, agreement: bool | None
) -> None:
    journal = tmp_path / "requests.jsonl"
    rows = [
        {"request_id": "a", "phase": "start"},
        {"request_id": "a", "phase": "usage", "cost_usd": 0.025},
        {"request_id": "a", "phase": "end", "reason": None},
    ]
    journal.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    accounting = record_agent_cost(journal, reported, {}, complete=complete)
    assert accounting["cost_usd"] == 0.025
    assert accounting["_cost_complete"]
    assert accounting["proxy"]["cli_usd"] == reported
    assert accounting["proxy"]["cli_complete"] is complete
    assert accounting["proxy"]["agreement"] is agreement

    with journal.open("a", encoding="utf-8") as stream:
        stream.write('{"request_id":')
    assert not record_agent_cost(journal, reported, {}, complete=complete)["_cost_complete"]


@pytest.mark.parametrize("source", ["journal", "translator"])
def test_unpriced_proxy_request_excludes_cli_bill_from_runner_spend(tmp_path: Path, source: str) -> None:
    journal = tmp_path / "requests.jsonl" if source == "journal" else None
    meter = None
    if journal is not None:
        journal.write_text('{"request_id":"a","phase":"start"}\n', encoding="utf-8")
    else:
        meter = {"cost_usd": None, "requests": 1, "unresolved": 1}

    attempt = AttemptCost()
    with bind_provider_event_sink(attempt.observe):
        raw = record_agent_cost(journal, 1.25, {}, complete=True, meter=meter)
    assert raw["proxy"]["cli_usd"] == 1.25 and raw["proxy"]["cli_complete"]
    assert raw["cost_usd"] is None and not raw["_cost_complete"]
    assert raw["cost_source"] == "proxy"
    assert attempt.known_cost_usd is None
    summary = summarize_attempts([{**attempt.snapshot(), "outcome": "success"}])
    assert summary["known_cost_usd"] is None and summary["total_cost_usd"] is None


def test_matching_cli_subtotal_cannot_hide_a_second_open_request(tmp_path: Path) -> None:
    journal = tmp_path / "requests.jsonl"
    rows = [
        {"request_id": "a", "phase": "start"},
        {"request_id": "b", "phase": "start"},
        {"request_id": "a", "phase": "usage", "cost_usd": 0.025},
        {"request_id": "a", "phase": "end", "reason": None},
    ]
    journal.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    accounting = record_agent_cost(journal, 0.025, {}, complete=True)
    assert accounting["cost_usd"] == 0.025
    assert not accounting["_cost_complete"]


def test_agent_sees_one_document_and_only_the_local_model_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = os.environ.get("EXTRACT_BENCH_TEST_IMAGE")
    if image is None:
        pytest.skip("Set EXTRACT_BENCH_TEST_IMAGE to exercise the Docker boundary")
    monkeypatch.setenv("HOST_ONLY_VARIABLE", "private")
    work = tmp_path / "work"
    work.mkdir()
    sidecar = tmp_path / "adapter.py"
    sidecar.write_text(
        """import json, socket, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class Reply(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(config["marker"].encode())
config = json.loads(sys.stdin.readline())
assert config["key"] == "fixture-secret"
with HTTPServer((sys.argv[1].split("/")[0],8080),Reply) as server:
    print(json.dumps({"phase":"ready","host":socket.gethostname(),"address":sys.argv[1]}),flush=True)
    server.handle_request()
    sys.stdin.read()
""",
        encoding="utf-8",
    )
    command = """import os, pathlib, sys, urllib.request
assert os.getuid()==10001
assert sys.stdin.read()=="prompt"
assert "HOST_ONLY_VARIABLE" not in os.environ
assert "fixture-secret" not in str(os.environ)
assert not pathlib.Path("/var/run/docker.sock").exists()
assert not pathlib.Path("/proxy.py").exists()
assert pathlib.Path("input.pdf").read_bytes()==b"synthetic"
assert not pathlib.Path("other.pdf").exists()
assert not pathlib.Path("/inputs/work/other.pdf").exists()
assert not any(row.split()[1]=="00000000" for row in pathlib.Path("/proc/net/route").read_text().splitlines()[1:])
with urllib.request.urlopen("http://model-gateway:8080/test",timeout=5) as response:
    pathlib.Path("output.json").write_bytes(response.read())
"""
    host = runtime.ProxyHost()
    first = IsolatedAgent(image, tmp_path, host=host)
    second = IsolatedAgent(image, tmp_path, host=host)
    first_done = threading.Event()
    both_ready = threading.Barrier(2, timeout=60)
    listen = host.listen

    @contextmanager
    def overlap(proxy: Proxy, network: str, journal: Path, budget: runtime.ExecutionBudget) -> Generator[None]:
        with listen(proxy, network, journal, budget):
            both_ready.wait()
            if network == second.name:
                assert first_done.wait(timeout=60)
            yield

    monkeypatch.setattr(host, "listen", overlap)

    def run(agent: IsolatedAgent, marker: str) -> None:
        job = work / marker
        job.mkdir()
        (job / "input.pdf").write_bytes(b"synthetic")
        (job / "other.pdf").write_bytes(b"private")
        rc, stderr = agent.run(
            proxy=Proxy(sidecar, {"key": "fixture-secret", "marker": marker}),
            cmd=["python", "-c", command],
            env={},
            prompt="prompt",
            workdir=job,
            inputs=["input.pdf"],
            home_files={},
            outputs=["output.json"],
            lines=[],
        )
        assert rc == 0, stderr
        assert (job / "output.json").read_text(encoding="utf-8") == marker

    # The second listener has to remain reachable after the first detaches.
    with ThreadPoolExecutor(max_workers=2) as pool:
        later = pool.submit(run, second, "later")
        try:
            run(first, "first")
        finally:
            first_done.set()
        later.result()
    a, b = (json.loads(agent.journal.read_text(encoding="utf-8")) for agent in (first, second))
    assert a["host"] == b["host"]
    assert a["address"] != b["address"]


def test_same_tag_cannot_resume_with_different_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    images = iter(["first", "first", "rebuilt"])
    monkeypatch.setattr(runtime, "resolve_image", lambda name: next(images))
    runtime.pin_image(tmp_path, "tag", "1.0.0")
    assert runtime.pin_image(tmp_path, "tag", "1.0.0") == "first"
    with pytest.raises(ProviderConfigError, match="fresh output directory"):
        runtime.pin_image(tmp_path, "tag", "1.0.0")
