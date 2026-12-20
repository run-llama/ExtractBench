"""Local model endpoints for exercising the real proxy transport."""

from __future__ import annotations

import ssl
import threading
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def vendor_url() -> Iterator[Callable[..., str]]:
    with ExitStack() as cleanup:

        def serve(handle: Callable[[BaseHTTPRequestHandler], None], tls: ssl.SSLContext | None = None) -> str:
            class Vendor(BaseHTTPRequestHandler):
                def do_POST(self) -> None:
                    handle(self)

                do_GET = do_POST  # noqa: N815 - BaseHTTPRequestHandler dispatches by HTTP verb.

                def log_message(self, *_args: object) -> None:
                    pass

            server = cleanup.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), Vendor))
            if tls is not None:
                server.socket = tls.wrap_socket(server.socket, server_side=True)
            thread = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
            thread.start()
            cleanup.callback(thread.join)
            cleanup.callback(server.shutdown)
            return f"{'https' if tls is not None else 'http'}://127.0.0.1:{server.server_port}"

        yield serve


@pytest.fixture
def local_proxy() -> Any:
    """Exercise the packaged gateway on loopback with a fixture vendor."""
    from extract_bench.inference.agents.chat import Gateway, serving
    from extract_bench.inference.agents.ledger import AttemptLedger
    from extract_bench.inference.agents.runtime import Proxy, private_trace, wire_path

    @contextmanager
    def start(proxy: Proxy, journal: Path, ledger: AttemptLedger | None = None) -> Iterator[str]:
        config = {**proxy.config, "remaining_s": 60, "attempt": journal.name}
        meter = AttemptLedger(journal) if ledger is None else ledger
        with meter.measure(), journal.open("xb", buffering=0) as log, private_trace(wire_path(journal)) as wire:
            gateway = Gateway(("127.0.0.1", 0), config)
            gateway.journal = log
            gateway.wire = wire
            with serving(gateway):
                yield f"http://127.0.0.1:{gateway.server_port}"

    return start


@pytest.fixture
def agent_cli(monkeypatch: pytest.MonkeyPatch, local_proxy: Any) -> Any:
    """Substitute only the Docker boundary. Run the real harness, listener and ledger."""
    from extract_bench.inference.agents import runtime

    def install(cli: Callable[..., tuple[int, str]], version: str = "1.2.3") -> dict[str, str]:
        monkeypatch.setattr(runtime, "resolve_image", lambda image: "sha256:fixture")
        monkeypatch.setattr(runtime.IsolatedAgent, "probe", lambda self, executable: version)

        def run(agent: runtime.IsolatedAgent, *, proxy: runtime.Proxy, **job: Any) -> tuple[int, str]:
            with local_proxy(proxy, agent.journal, agent.ledger) as url:
                return cli(url, **job)

        monkeypatch.setattr(runtime.IsolatedAgent, "run", run)
        monkeypatch.setattr(
            "extract_bench.inference.providers.extract.cli_harness.CliHarness.installation",
            runtime.Installation("image", "cli", "digest"),
        )
        return {"harness_version": version}

    return install
