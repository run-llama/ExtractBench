"""Host-side Docker cleanup. Run by file path with only the standard library."""

from __future__ import annotations

import subprocess
import sys
import time


def remove(*args: str) -> None:
    result = subprocess.run(["docker", *args], capture_output=True, timeout=30, check=False)
    if result.returncode != 0 and b"No such container" not in result.stderr:
        raise RuntimeError(result.stderr.decode(errors="replace"))


def main() -> None:
    _, container, network = sys.argv
    # The controller owns the only writer. A crash can leave a Docker create
    # in progress, so give the daemon time to finish before reclaiming names.
    if sys.stdin.buffer.read(1) == b"":
        time.sleep(1)
    try:
        remove("rm", "--force", "--volumes", container)
    finally:
        if network != "":
            # After a crash the shared proxy may still be detaching from this bridge.
            for attempt in range(11):
                try:
                    remove("network", "rm", "--force", network)
                    break
                except RuntimeError as error:
                    if "active endpoints" not in str(error) or attempt == 10:
                        raise
                    time.sleep(0.5)


if __name__ == "__main__":
    main()
