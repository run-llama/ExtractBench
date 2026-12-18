"""Per-attempt CLI containers and network listeners on a shared proxy host."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import select
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid
from collections.abc import Generator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

from extract_bench.inference.agents.chat import PATH, RESPONSES
from extract_bench.inference.agents.ledger import AttemptLedger
from extract_bench.inference.agents.pricing import PricePlan, chat_plan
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
class Installation:
    image: str
    container: str
    digest: str


@contextmanager
def install_cli(package: str, version: str) -> Generator[Installation]:
    """Keep one stopped installer as the read-only volume source for every document."""
    image = (
        subprocess.run(
            ["docker", "build", "--load", "--provenance=false", "--quiet", "-"],
            input=Path(__file__).with_name("agent.Dockerfile").read_bytes(),
            stdout=subprocess.PIPE,
            check=True,
        )
        .stdout.decode()
        .strip()
    )
    name = "extract-cli-" + uuid.uuid4().hex
    with _docker_resources(name):
        subprocess.run(
            [
                "docker",
                "run",
                "-i",
                "--name",
                name,
                *_CONTAINER,
                "--volume",
                "/opt/cli",
                image,
                "python",
                "-",
                package,
                version,
            ],
            input=Path(__file__).with_name("_install.py").read_bytes(),
            check=True,
        )
        # Hash in a fresh, offline container. npm can resolve different dependencies
        # for the same top-level version. Ignore timestamps and preserve executable modes.
        probe = name + "-hash"
        with _docker_resources(probe):
            result = _docker(
                "run",
                "--name",
                probe,
                *_CONTAINER,
                "--network=none",
                "--volumes-from",
                name + ":ro",
                image,
                "bash",
                "-eo",
                "pipefail",
                "-c",
                "tar --sort=name --mtime=@0 -cf - -C /opt/cli . | sha256sum",
            )
        yield Installation(image, name, result.decode().split()[0])


@dataclass(frozen=True)
class Proxy:
    """Per-attempt gateway settings. Keep credentials out of logs and command lines."""

    config: Mapping[str, Any] = field(repr=False)


def stream_proxy(
    url: str,
    key: str,
    model: str,
    plan: PricePlan,
    *,
    translation: Mapping[str, Any] | None = None,
    gemini: Mapping[str, Any] | None = None,
) -> Proxy:
    from urllib.parse import urlsplit

    route = urlsplit(url).path
    if gemini is not None:
        route = "gemini"
    elif translation is not None:
        route = RESPONSES
    elif route.endswith("/chat/completions"):
        route = PATH
    return Proxy(
        {
            "url": url,
            "route": route,
            "translation": translation,
            "gemini": gemini,
            "key": key,
            "model": model,
            "rates": plan.rates,
            "session_threshold": plan.session_threshold,
            "request_tier": plan.request_tier,
        },
    )


def chat_proxy(config: Mapping[str, Any], url: str, key: str) -> Proxy:
    return stream_proxy(
        url,
        key,
        config["model"],
        chat_plan(config),
    )


def _docker(*args: str, timeout: float = 60) -> bytes:
    return subprocess.run(["docker", *args], capture_output=True, timeout=timeout, check=True).stdout


@contextmanager
def _docker_resources(container: str, network: str = "") -> Generator[None]:
    """Assign cleanup before creation, even if the controller is killed without unwinding."""
    script = Path(__file__).with_name("_cleanup.py")
    with subprocess.Popen(
        [sys.executable, "-I", "-S", str(script), container, network],
        stdin=subprocess.PIPE,
        start_new_session=True,
    ) as guard:
        try:
            yield
        finally:
            guard.communicate(b"1")
            if guard.returncode != 0:
                raise ProviderPermanentError(f"Docker cleanup failed for {container}")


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


class ProxyHost:
    """Share the trusted container across overlapping attempts of one harness."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._users = 0
        self._lifetime = ExitStack()
        self._name = ""

    @contextmanager
    def _lease(self, budget: ExecutionBudget) -> Generator[str]:
        # Serialize the first start and last teardown only. Calls and drains run
        # independently, including when one attempt is cancelled.
        with self._lock:
            budget.remaining()
            if self._users == 0:
                self._name = self._lifetime.enter_context(_proxy_container(budget))
            self._users += 1
        try:
            yield self._name
        finally:
            with self._lock:
                self._users -= 1
                if self._users == 0:
                    self._lifetime.close()

    @contextmanager
    def listen(
        self,
        proxy: Proxy,
        network: str,
        journal: Path,
        budget: ExecutionBudget,
    ) -> Generator[None]:
        with self._lease(budget) as name, ExitStack() as cleanup:
            _docker("network", "connect", "--alias", "model-gateway", network, name)
            cleanup.callback(_docker, "network", "disconnect", network, name)
            # The alias exists on every internal bridge. Only the controller
            # knows which interface belongs to this attempt.
            interface = json.loads(
                _docker(
                    "inspect",
                    "--format",
                    '{{json (index .NetworkSettings.Networks "' + network + '")}}',
                    name,
                )
            )
            address = f"{interface['IPAddress']}/{interface['IPPrefixLen']}"
            with _listener(name, address, proxy.config, journal, budget):
                yield


@contextmanager
def _proxy_container(budget: ExecutionBudget) -> Generator[str]:
    name = "extract-proxy-" + uuid.uuid4().hex
    outbound = name + "-out"
    with _docker_resources(name, outbound):
        _docker("network", "create", outbound)
        # Keep PID 1 attached to controller stdin so EOF also ends the host
        # if the controller disappears. Only the trusted adapter is mounted.
        command = [
            "docker",
            "run",
            "-i",
            "--name",
            name,
            *_CONTAINER,
            "--read-only",
            "--network",
            outbound,
            "--mount",
            f"type=bind,src={Path(__file__).parent},dst=/opt/extract_bench/inference/agents,readonly",
            "--mount",
            f"type=bind,src={Path(__file__).parents[2] / 'utils/gemini_pricing.py'},"
            "dst=/opt/extract_bench/utils/gemini_pricing.py,readonly",
            "--entrypoint",
            "python",
            PROXY_IMAGE,
            "-I",
            "-u",
            "-c",
            "import sys; print('ready'); sys.stdin.read()",
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            assert proc.stdin is not None and proc.stdout is not None
            try:
                readable, _, _ = select.select([proc.stdout], [], [], min(30, budget.remaining()))
                if len(readable) == 0 or proc.stdout.readline() != b"ready\n":
                    raise ProviderConfigError("Shared proxy container failed to start")
                yield name
            finally:
                proc.stdin.close()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()


def wire_path(journal: Path) -> Path:
    return journal.with_suffix(".wire.jsonl.gz")


@contextmanager
def private_trace(path: Path) -> Generator[gzip.GzipFile]:
    with (
        os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=1) as wire,
    ):
        yield wire


def _drain(source: IO[bytes], journal: Path) -> None:
    """Keep document contents in a private compressed file, separate from spend telemetry."""
    with source, journal.open("xb", buffering=0) as ledger, private_trace(wire_path(journal)) as wire:
        for line in source:
            if line.startswith(b"@"):
                wire.write(line[1:])
            else:
                ledger.write(line)
                wire.flush()


@contextmanager
def _capture(command: list[str], journal: Path) -> Generator[subprocess.Popen[bytes]]:
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        assert proc.stdout is not None
        with ThreadPoolExecutor(max_workers=1) as worker:
            drain = worker.submit(_drain, proc.stdout, journal)
            try:
                yield proc
            finally:
                if proc.poll() is None:
                    proc.kill()
                drain.result()


@contextmanager
def _listener(
    name: str,
    address: str,
    config: Mapping[str, Any],
    journal: Path,
    budget: ExecutionBudget,
) -> Generator[None]:
    # Each docker exec owns its own pipes, request counters, credential and
    # stop flag. Bound the remote process even if the local Docker client dies.
    command = [
        "docker",
        "exec",
        "-i",
        name,
        "timeout",
        "--kill-after=2",
        str(budget.remaining()),
        "python",
        "-I",
        "-u",
        "-c",
        "import sys;sys.path.insert(0,'/opt');from extract_bench.inference.agents.chat import main;main()",
        address,
    ]
    with _capture(command, journal) as proc:
        assert proc.stdin is not None
        try:
            settings = {**config, "remaining_s": budget.remaining(), "attempt": journal.name}
            proc.stdin.write(json.dumps(settings, allow_nan=False).encode() + b"\n")
            proc.stdin.flush()
            deadline = time.monotonic() + min(30, budget.remaining())
            while not journal.exists():
                if proc.poll() is not None or time.monotonic() >= deadline:
                    raise ProviderConfigError("Model proxy failed to create its journal")
                budget.wait(0.05)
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
            if proc.wait(timeout=budget.remaining()) != 0:
                raise ProviderPermanentError("Model proxy exited before reconciliation")
        finally:
            if proc.poll() is None:
                proc.stdin.close()
                proc.kill()


def resolve_image(image: str) -> str:
    if not isinstance(image, str) or len(image) == 0 or image.startswith("-"):
        raise ProviderConfigError("Expected an installed Docker image")
    try:
        return _docker("image", "inspect", "--format", "{{.Id}}", image).decode().strip()
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise ProviderConfigError(f"Expected Docker and an installed agent image: {image}") from exc


def pin_image(directory: Path, image: str, version: str, *, settings: Mapping[str, Any], cli_sha256: str) -> str:
    """Refuse to mix different environments, CLI contents or pipelines on resume."""
    image_id = resolve_image(image)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "_agent.json"
    if not path.exists() and any(directory.iterdir()):
        raise ProviderConfigError("Unpinned results already exist. Use a fresh output directory.")
    # Store only the fingerprint. Configs can contain provider credentials.
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True, allow_nan=False).encode()).hexdigest()
    # The Python image runs the bind-mounted gateway and pricing sources.
    agents = Path(__file__).parent
    sources = sorted(agents.glob("*.py"))
    sources.extend(agents.parents[1] / "utils" / name for name in ("gemini_pricing.py", "model_prices.py"))
    providers = agents.parent / "providers"
    # Price tables and route selection live in provider modules. Hash actual
    # source bytes so an installed wheel and checkout use the same check.
    sources.extend(providers / "extract" / name for name in ("cli_harness.py", "agent_evidence.py"))
    provider = settings.get("provider_name")
    dependencies = {
        "agy_extract": ["gemini_cli_extract"],
        "codex_glm_extract": ["codex_code_extract", "codex_deepseek_extract"],
        "codex_deepseek_extract": ["codex_code_extract"],
        "muse_code_extract": ["codex_code_extract"],
    }
    if isinstance(provider, str):
        modules = dependencies.get(provider, [])
        if provider != "codex_glm_extract":
            modules = [provider, *modules]
        sources.extend(providers / "extract" / (module + ".py") for module in modules)

    pin = {
        "proxy_sha256": hashlib.sha256(b"".join(source.read_bytes() for source in sources)).hexdigest(),
        "image_id": image_id,
        "harness_version": version,
        "cli_sha256": cli_sha256,
        "proxy_image": PROXY_IMAGE,
        "proxy_mode": "shared",
        "web_tools": "disabled",
        "pipeline_sha256": digest,
    }
    try:
        with path.open("x", encoding="utf-8") as stream:
            json.dump(pin, stream)
    except FileExistsError:
        if json.loads(path.read_text(encoding="utf-8")) != pin:
            raise ProviderConfigError("Isolation configuration changed. Use a fresh output directory.") from None
    return image_id


class IsolatedAgent:
    """Staging, transport and lifetime are independent of the agent's prompt and CLI dialect."""

    def __init__(
        self,
        image: str,
        artifact_dir: str | Path | None,
        *,
        host: ProxyHost | None = None,
        cli_container: str | None = None,
    ) -> None:
        if artifact_dir is None:
            raise ProviderConfigError("Isolated agents require an artifact directory for request accounting")
        self.host = ProxyHost() if host is None else host
        self.budget = execution_budget()
        self.image = resolve_image(image)
        self._cli_mount = () if cli_container is None else ("--volumes-from", cli_container + ":ro")
        self.name = "extract-agent-" + uuid.uuid4().hex
        self.journal = Path(artifact_dir) / (self.name + ".requests.jsonl")
        self.ledger = AttemptLedger(self.journal)
        self.journal.parent.mkdir(parents=True, exist_ok=True)

    def probe(self, executable: str) -> str:
        name = self.name + "-probe"
        with _docker_resources(name):
            version = _docker(
                "run",
                "--name",
                name,
                *_CONTAINER,
                *self._cli_mount,
                "--network=none",
                "--entrypoint",
                executable,
                self.image,
                "--version",
                timeout=min(30, self.budget.remaining()),
            )
            return version.decode().strip()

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
        with ExitStack() as cleanup:
            # Only the mounted child needs to be readable by the container UID.
            # Keep its host parent private even when TMPDIR is shared.
            tmp = Path(cleanup.enter_context(tempfile.TemporaryDirectory())) / "inputs"
            tmp.mkdir()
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

            cleanup.enter_context(_docker_resources(self.name, self.name))
            _docker(
                "network",
                "create",
                "--internal",
                "--opt",
                "com.docker.network.bridge.gateway_mode_ipv4=isolated",
                self.name,
            )
            _docker(
                "create",
                "-i",
                "--name",
                self.name,
                *_CONTAINER,
                *self._cli_mount,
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
            with (
                self.ledger.measure(),
                self.host.listen(proxy, self.name, self.journal, self.budget),
                tempfile.TemporaryFile() as stdin,
            ):
                # Docker must be able to finish reading stdin across cancellation polls.
                stdin.write(prompt.encode("utf-8"))
                stdin.seek(0)
                with subprocess.Popen(
                    ["docker", "start", "-ai", self.name],
                    stdin=stdin,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                ) as proc:
                    try:
                        while True:
                            try:
                                stdout, stderr = proc.communicate(timeout=min(1, self.budget.remaining()))
                                break
                            except subprocess.TimeoutExpired:
                                continue
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                            _docker("kill", self.name)
            lines.extend(stdout.splitlines())
            if proc.returncode == 0:
                for name in outputs:
                    _output(self.name, name, workdir / name)
            return proc.returncode, stderr[-2000:]
