"""Run the isolation contract with EXTRACT_BENCH_TEST_IMAGE set to a local agent image."""

import json
import os
from pathlib import Path

import pytest

from extract_bench.inference.agents import runtime
from extract_bench.inference.agents.ledger import record_agent_cost
from extract_bench.inference.agents.runtime import IsolatedAgent, Proxy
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
    (work / "input.pdf").write_bytes(b"synthetic")
    (work / "other.pdf").write_bytes(b"private")
    sidecar = tmp_path / "adapter.py"
    sidecar.write_text(
        """import json, socket, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class Reply(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"ok":true}')
assert json.loads(sys.stdin.readline())["key"] == "fixture-secret"
with HTTPServer((socket.gethostbyname("model-gateway"),8080),Reply) as server:
    print(json.dumps({"phase":"ready"}),flush=True)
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
    runner = IsolatedAgent(image, tmp_path)
    rc, stderr = runner.run(
        proxy=Proxy(sidecar, {"key": "fixture-secret"}),
        cmd=["python", "-c", command],
        env={},
        prompt="prompt",
        workdir=work,
        inputs=["input.pdf"],
        home_files={},
        outputs=["output.json"],
        lines=[],
    )
    assert rc == 0, stderr
    assert json.loads((work / "output.json").read_text(encoding="utf-8")) == {"ok": True}


def test_same_tag_cannot_resume_with_different_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    images = iter(["first", "first", "rebuilt"])
    monkeypatch.setattr(runtime, "resolve_image", lambda name: next(images))
    runtime.pin_image(tmp_path, "tag", "1.0.0")
    assert runtime.pin_image(tmp_path, "tag", "1.0.0") == "first"
    with pytest.raises(ProviderConfigError, match="fresh output directory"):
        runtime.pin_image(tmp_path, "tag", "1.0.0")
