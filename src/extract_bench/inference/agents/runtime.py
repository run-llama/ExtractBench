"""One fresh CLI container, internal network and trusted sidecar per attempt."""

from __future__ import annotations

import io
import json
import os
import subprocess
import tarfile
import tempfile
import time
import uuid
from collections.abc import Generator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from extract_bench.inference.agents.ledger import record_agent_cost
from extract_bench.inference.limits import ExecutionBudget, execution_budget
from extract_bench.inference.providers.base import ProviderConfigError, ProviderPermanentError

# Standalone trusted Python runtime. Never run the credentialed proxy in the CLI image.
PROXY_IMAGE = "python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64"
BASE_URL = "http://model-gateway:8080/v1"
HOME = Path("/home/agent")
_CONTAINER = (
    "--pull=never",
    "--cap-drop=ALL",
    "--security-opt=no-new-privileges",
    "--user=10001:10001",
    "--pids-limit=256",
)


@dataclass(frozen=True)
class Proxy:
    """Trusted Python adapter. Its secrets travel only over the sidecar's stdin."""

    script: Path
    config: Mapping[str, Any] = field(repr=False)


def stream_proxy(
    url: str,
    key: str,
    model: str,
    rates: Mapping[str, float],
    limit: float | None,
    *,
    session_threshold: int | None = None,
    request_tier: tuple[int, Mapping[str, float]] | None = None,
) -> Proxy:
    from urllib.parse import urlsplit

    return Proxy(
        Path(__file__).with_name("chat.py"),
        {
            "url": url,
            "route": urlsplit(url).path,
            "key": key,
            "model": model,
            "rates": dict(rates),
            "max_cost_usd": limit,
            "session_threshold": session_threshold,
            "request_tier": request_tier,
        },
    )


def chat_proxy(config: Mapping[str, Any], url: str, key: str, limit: float | None) -> Proxy:
    return Proxy(
        Path(__file__).with_name("chat.py"),
        {
            "url": url,
            "key": key,
            "model": config["model"],
            "max_cost_usd": limit,
            "rates": {
                "input": config["input_price_per_1m"],
                "cached": config["cache_read_price_per_1m"],
                "output": config["output_price_per_1m"],
            },
        },
    )


def _docker(*args: str, timeout: float = 60) -> bytes:
    return subprocess.run(["docker", *args], capture_output=True, timeout=timeout, check=True).stdout


def _remove(*args: str) -> None:
    subprocess.run(["docker", *args], check=True, capture_output=True, timeout=30)


def _output(container: str, name: str, destination: Path) -> None:
    # Read only one regular file from a stopped container. Never extract an
    # agent-controlled archive, follow links or mount writable host directories.
    try:
        data = _docker("cp", f"{container}:/app/{name}", "-")
    except subprocess.CalledProcessError as exc:
        # Some CLIs exit successfully with an error event and no output file.
        # Let the provider parse that event and enforce its own output contract.
        if b"Could not find the file" in exc.stderr:
            return
        raise ProviderPermanentError(f"Failed to collect {name}") from exc
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        (member,) = archive.getmembers()
        if not member.isfile() or member.name != name:
            raise ProviderPermanentError("Invalid agent output file")
        source = archive.extractfile(member)
        assert source is not None
        destination.write_bytes(source.read())


@contextmanager
def _sidecar(
    proxy: Proxy,
    network: str,
    journal: Path,
    budget: ExecutionBudget,
) -> Generator[None]:
    name = network + "-proxy"
    command = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--name",
        name,
        *_CONTAINER,
        "--read-only",
        "--network",
        network + "-out",
        "--network",
        f"name={network},alias=model-gateway",
        "--mount",
        f"type=bind,src={proxy.script.resolve()},dst=/proxy.py,readonly",
        "--entrypoint",
        "python",
        PROXY_IMAGE,
        "-I",
        "-u",
        "/proxy.py",
    ]
    with journal.open("xb") as output, subprocess.Popen(command, stdin=subprocess.PIPE, stdout=output) as proc:
        assert proc.stdin is not None
        try:
            proc.stdin.write(json.dumps(proxy.config, allow_nan=False).encode() + b"\n")
            proc.stdin.flush()
            deadline = time.monotonic() + min(30, budget.remaining())
            with journal.open("rb") as stream:
                while True:
                    if proc.poll() is not None or time.monotonic() >= deadline:
                        raise ProviderConfigError("Model proxy failed to start")
                    line = stream.readline()
                    if line.endswith(b"\n"):
                        if json.loads(line)["phase"] != "ready":
                            raise ProviderConfigError("Invalid proxy handshake")
                        break
                    stream.seek(-len(line), os.SEEK_CUR)
                    budget.wait(0.05)
            yield
            proc.stdin.close()
            if proc.wait(timeout=min(310, budget.remaining())) != 0:
                raise ProviderPermanentError("Model proxy exited before reconciliation")
        finally:
            if proc.poll() is None:
                _remove("rm", "-f", name)


@contextmanager
def _account_interruption(journal: Path) -> Generator[None]:
    try:
        yield
    except (TimeoutError, subprocess.SubprocessError, OSError, tarfile.TarError):
        if journal.is_file():
            record_agent_cost(journal, None, {}, complete=False)
        raise


def resolve_image(image: str) -> str:
    if not isinstance(image, str) or len(image) == 0 or image.startswith("-"):
        raise ProviderConfigError("Expected an installed Docker image")
    try:
        return _docker("image", "inspect", "--format", "{{.Id}}", image).decode().strip()
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise ProviderConfigError(f"Expected Docker and an installed agent image: {image}") from exc


def pin_image(directory: Path, image: str, version: str) -> str:
    """Resolve a mutable tag once and keep resumes on the same image and harness."""
    image_id = resolve_image(image)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "_agent.json"
    pin = {"image_id": image_id, "harness_version": version, "proxy_image": PROXY_IMAGE}
    try:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(pin, stream)
    except FileExistsError:
        if json.loads(path.read_text(encoding="utf-8")) != pin:
            raise ProviderConfigError("Isolation configuration changed. Use a fresh output directory.") from None
    return image_id


class IsolatedAgent:
    """Staging, transport and lifetime are independent of the agent's prompt and CLI dialect."""

    def __init__(self, image: str, artifact_dir: str | Path | None) -> None:
        if artifact_dir is None:
            raise ProviderConfigError("Isolated agents require an artifact directory for request accounting")
        self.budget = execution_budget()
        self.image = resolve_image(image)
        self.name = "extract-agent-" + uuid.uuid4().hex
        self.journal = Path(artifact_dir) / (self.name + ".requests.jsonl")
        self.journal.parent.mkdir(parents=True, exist_ok=True)

    def probe(self, executable: str) -> str:
        return (
            _docker(
                "run",
                "--rm",
                *_CONTAINER,
                "--network=none",
                "--entrypoint",
                executable,
                self.image,
                "--version",
                timeout=min(30, self.budget.remaining()),
            )
            .decode()
            .strip()
        )

    def run(
        self,
        *,
        proxy: Proxy,
        cmd: Sequence[str],
        env: Mapping[str, str],
        prompt: str,
        workdir: Path,
        inputs: Sequence[str],
        home_files: Mapping[str, str],
        outputs: Sequence[str],
        lines: list[str],
    ) -> tuple[int, str]:
        with _account_interruption(self.journal), ExitStack() as cleanup:
            tmp = Path(cleanup.enter_context(tempfile.TemporaryDirectory()))
            # Only these inputs enter the untrusted container. The mount and its parent
            # contain neither the journal nor any other document.
            for filename in [*inputs, *outputs]:
                if Path(filename).name != filename or filename in {"", ".."}:
                    raise ValueError("Expected an individual workspace filename")
            (tmp / "work").mkdir()
            (tmp / "home").mkdir()
            for filename in inputs:
                (tmp / "work" / filename).write_bytes((workdir / filename).read_bytes())
            for filename, text in home_files.items():
                if Path(filename).is_absolute() or ".." in Path(filename).parts:
                    raise ValueError("Expected a relative config path")
                path = tmp / "home" / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            for path in [tmp, *tmp.rglob("*")]:
                path.chmod(0o755 if path.is_dir() else 0o644)

            for suffix, options in (
                ("", ["--internal", "--opt", "com.docker.network.bridge.gateway_mode_ipv4=isolated"]),
                ("-out", []),
            ):
                network = self.name + suffix
                _docker("network", "create", *options, network)
                cleanup.callback(_remove, "network", "rm", network)
            # The sidecar alone joins both networks. The agent never receives
            # the Docker socket, the provider key or the controller environment.
            _docker(
                "create",
                "-i",
                "--name",
                self.name,
                *_CONTAINER,
                "--network",
                self.name,
                "--workdir",
                "/app",
                "--env",
                f"HOME={HOME}",
                *(f"--env={k}={v}" for k, v in env.items()),
                "--mount",
                f"type=bind,src={tmp},dst=/inputs,readonly",
                "--entrypoint",
                "/bin/sh",
                self.image,
                "-ec",
                'cp -R /inputs/home/. "$HOME/"; cp -R /inputs/work/. .; exec "$@"',
                "agent",
                *cmd,
            )
            cleanup.callback(_remove, "rm", "-f", self.name)
            with _sidecar(proxy, self.name, self.journal, self.budget):
                with subprocess.Popen(
                    ["docker", "start", "-ai", self.name],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                ) as proc:
                    try:
                        data: str | None = prompt
                        while True:
                            try:
                                stdout, stderr = proc.communicate(data, timeout=min(1, self.budget.remaining()))
                                break
                            except subprocess.TimeoutExpired:
                                data = None
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                            _docker("kill", self.name)
            lines.extend(stdout.splitlines())
            if proc.returncode == 0:
                for name in outputs:
                    _output(self.name, name, workdir / name)
            return proc.returncode, stderr[-2000:]
