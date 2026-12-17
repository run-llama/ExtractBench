"""Run the isolation contract with EXTRACT_BENCH_TEST_IMAGE set to a local agent image."""

import json
import os
import subprocess
import sys
import threading
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import pytest

from extract_bench.inference.agents import runtime
from extract_bench.inference.agents.ledger import AttemptLedger
from extract_bench.inference.agents.runtime import IsolatedAgent, Proxy
from extract_bench.inference.cost_accounting import AttemptCost, summarize_attempts
from extract_bench.inference.events import bind_provider_event_sink
from extract_bench.inference.providers.base import ProviderConfigError


def settled(journal: Path) -> AttemptLedger:
    ledger = AttemptLedger(journal)
    with ledger.measure():
        pass
    return ledger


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
    accounting = settled(journal).report(reported, {}, complete=complete)
    assert accounting["cost_usd"] == 0.025
    assert accounting["_cost_complete"]
    assert accounting["proxy"]["cli_usd"] == reported
    assert accounting["proxy"]["cli_complete"] is complete
    assert accounting["proxy"]["agreement"] is agreement

    with journal.open("a", encoding="utf-8") as stream:
        stream.write('{"request_id":')
    assert not settled(journal).report(reported, {}, complete=complete)["_cost_complete"]


def test_unpriced_proxy_request_excludes_cli_bill_from_runner_spend(tmp_path: Path) -> None:
    journal = tmp_path / "requests.jsonl"
    journal.write_text('{"request_id":"a","phase":"start"}\n', encoding="utf-8")
    attempt = AttemptCost()
    with bind_provider_event_sink(attempt.observe):
        raw = settled(journal).report(1.25, {}, complete=True)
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
    accounting = settled(journal).report(0.025, {}, complete=True)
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
    command = """import json, os, pathlib, sys, urllib.request
assert os.getuid()==10001
assert sys.stdin.read()=="prompt"
assert "HOST_ONLY_VARIABLE" not in os.environ
assert "fixture-secret" not in str(os.environ)
assert not pathlib.Path("/var/run/docker.sock").exists()
assert not pathlib.Path("/opt/extract_bench").exists()
assert pathlib.Path("input.pdf").read_bytes()==b"synthetic"
assert not pathlib.Path("other.pdf").exists()
assert not pathlib.Path("/inputs/work/other.pdf").exists()
assert not any(row.split()[1]=="00000000" for row in pathlib.Path("/proc/net/route").read_text().splitlines()[1:])
with urllib.request.urlopen("http://model-gateway:8080/v1/models",timeout=5) as response:
    pathlib.Path("output.json").write_text(json.load(response)["models"][0]["slug"])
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
            proxy=runtime.stream_proxy(
                "https://example.invalid/chat/completions",
                "fixture-secret",
                marker,
                runtime.PricePlan({}),
                None,
                translation={
                    "model": marker,
                    "display_name": marker,
                    "description": marker,
                    "context_window": 1000,
                    "comp_hash": marker,
                },
            ),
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
    with (
        patch.object(runtime, "_listener", wraps=runtime._listener) as listeners,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        later = pool.submit(run, second, "later")
        try:
            run(first, "first")
        finally:
            first_done.set()
        later.result()
    a, b = listeners.call_args_list
    assert a.args[0] == b.args[0] and a.args[1] != b.args[1]


def test_slow_docker_reader_receives_entire_prompt_after_cancellation_poll(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Delay the first read past the one-second cancellation poll with more
    # input than fits in a pipe. The reader must get the full prompt and EOF.
    docker = tmp_path / "docker"
    docker.write_text("#!/bin/sh\nsleep 1.25\ncat\n", encoding="utf-8")
    docker.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    prompt = "字段" * 200_000
    lines: list[str] = []
    with (
        runtime.ExecutionBudget(8).activate(),
        patch.object(runtime, "resolve_image", return_value="image"),
        patch.object(runtime, "_docker"),
        patch.object(runtime, "_docker_resources"),
        patch.object(runtime.ProxyHost, "listen"),
    ):
        code, stderr = IsolatedAgent("image", tmp_path).run(
            proxy=Proxy({}),
            cmd=["agent"],
            env={},
            prompt=prompt,
            workdir=tmp_path,
            inputs=[],
            home_files={},
            outputs=[],
            lines=lines,
        )
    assert code == 0, stderr
    assert lines == [prompt]


def test_controller_exit_reclaims_shared_proxy_and_network() -> None:
    if os.environ.get("EXTRACT_BENCH_TEST_IMAGE") is None:
        pytest.skip("Set EXTRACT_BENCH_TEST_IMAGE to exercise the Docker boundary")
    # Exit without running any Python finally blocks. The cleanup process
    # inherits the capture pipes, so EOF also waits for its Docker commands.
    controller = """
import os
from extract_bench.inference.agents import runtime
with runtime._proxy_container(runtime.ExecutionBudget(60)) as name:
    print(name, flush=True)
    os._exit(17)
"""
    result = subprocess.run(
        [sys.executable, "-c", controller],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 17, result.stderr
    name = result.stdout.strip()
    assert name.startswith("extract-proxy-")
    assert name not in runtime._docker("ps", "-a", "--format", "{{.Names}}").decode().splitlines()
    assert name + "-out" not in runtime._docker("network", "ls", "--format", "{{.Name}}").decode().splitlines()


def test_same_tag_cannot_resume_with_different_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    images = iter(["first", "first", "rebuilt"])
    monkeypatch.setattr(runtime, "resolve_image", lambda name: next(images))
    runtime.pin_image(tmp_path, "tag", "1.0.0", settings={"model": "a"})
    assert runtime.pin_image(tmp_path, "tag", "1.0.0", settings={"model": "a"}) == "first"
    with pytest.raises(ProviderConfigError, match="fresh output directory"):
        runtime.pin_image(tmp_path, "tag", "1.0.0", settings={"model": "a"})


def test_staged_input_has_a_private_host_parent(tmp_path: Path) -> None:
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o755)
    shared.chmod(0o755)
    (tmp_path / "input.pdf").write_bytes(b"synthetic")
    with (
        patch.object(runtime, "resolve_image", return_value="image"),
        patch.object(runtime.tempfile, "tempdir", str(shared)),
        patch.object(runtime, "_docker") as docker,
        patch.object(runtime, "_docker_resources"),
        patch.object(runtime.ProxyHost, "listen", side_effect=ProviderConfigError("stop before launch")),
    ):

        def check_mount(*args: str) -> bytes:
            if args[0] == "create":
                mount = args[args.index("--mount") + 1]
                root = Path(mount.split("src=")[1].split(",")[0])
                assert root.parent.stat().st_mode & 0o077 == 0
                assert (root / "work" / "input.pdf").read_bytes() == b"synthetic"
            return b""

        docker.side_effect = check_mount
        with pytest.raises(ProviderConfigError, match="stop before launch"):
            IsolatedAgent("image", tmp_path).run(
                proxy=Proxy({}),
                cmd=["agent"],
                env={},
                prompt="",
                workdir=tmp_path,
                inputs=["input.pdf"],
                home_files={},
                outputs=[],
                lines=[],
            )


def test_alias_cannot_mix_isolated_settings_or_direct_outputs(tmp_path: Path) -> None:
    from extract_bench.inference.cli import InferenceCLI

    def reaches_dataset(level: str, isolated: bool) -> bool:
        with (
            patch.object(runtime, "resolve_image", return_value="image"),
            patch("extract_bench.inference.cli.load_test_cases", side_effect=ValueError("stop at dataset")) as load,
        ):
            InferenceCLI().run(
                f"codex_code_extract_gpt_5_5_{level}",
                input_dir=tmp_path,
                output_dir=tmp_path if isolated else tmp_path / "isolated",
                pipeline_name_override="alias",
                harness_version="1.0.0",
                isolated_image="image" if isolated else None,
                force_exit_on_completion=False,
            )
            return load.called

    assert reaches_dataset("low", True)
    assert reaches_dataset("low", True)
    assert not reaches_dataset("high", True)
    assert not reaches_dataset("low", False)
    output = tmp_path / "isolated" / "alias"
    (output / "_agent.json").unlink()
    (output / "old.result.json").write_text("{}", encoding="utf-8")
    assert not reaches_dataset("low", True)


def test_resume_detects_changed_runtime_even_with_same_image(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime, "resolve_image", lambda _: "same-image")
    runtime.pin_image(tmp_path, "fixture", "1.0.0", settings={})
    read_bytes = Path.read_bytes

    def changed(path: Path) -> bytes:
        contents = read_bytes(path)
        return contents + b"# changed" if path == Path(runtime.__file__) else contents

    monkeypatch.setattr(Path, "read_bytes", changed)
    with pytest.raises(ProviderConfigError, match="configuration changed"):
        runtime.pin_image(tmp_path, "fixture", "1.0.0", settings={})
