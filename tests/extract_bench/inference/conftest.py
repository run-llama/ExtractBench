"""Local model endpoints for exercising the real proxy transport."""

from __future__ import annotations

import ssl
import threading
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


@pytest.fixture
def vendor_url() -> Iterator[Callable[..., str]]:
    with ExitStack() as cleanup:

        def serve(handle: Callable[[BaseHTTPRequestHandler], None], tls: ssl.SSLContext | None = None) -> str:
            class Vendor(BaseHTTPRequestHandler):
                def do_POST(self) -> None:
                    handle(self)

                do_GET = do_POST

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
