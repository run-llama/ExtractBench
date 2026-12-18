"Install one CLI in a fresh Docker volume. Run inside the uncredentialed setup container."

from __future__ import annotations

import hashlib
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

PREFIX = Path("/opt/cli")
# Standalone Linux x86-64 releases come from the vendor's release manifest.
_RELEASES = {
    ("agy", "1.5.12"): (
        "https://storage.googleapis.com/antigravity-public/antigravity-cli/"
        "1.5.12-5281398513336320/linux-x64/cli_linux_x64.tar.gz",
        "26de25fccb3fbf0b093e090ce14a14ac1df1ec3e90ef4ea6106887d3a81b0cc9"
        "edb0dadea7b9101d07f9606eba159062a6fb7b78e91b73f7520684a24db73428",
    ),
    ("muse", "1.4.28"): (
        "https://lookaside.facebook.com/lookaside/muse/download/"
        "?channel=muse&version=1.4.28-R10562.1&file=muse-x86-linux",
        "987080744b3928c3dd9b6ad1165632991b089c044609af7daec1efcd303d4202",
    ),
    ("muse", "1.5.0"): (
        "https://lookaside.facebook.com/lookaside/muse/download/"
        "?channel=muse&version=1.5.0-R11039.1&file=muse-x86-linux",
        "7dba01d1065a465f30db9a2042cc257cfd754975f34313e26f4ae8ab5240428d",
    ),
}


def standalone(name: str, version: str) -> None:
    if platform.machine() != "x86_64" or (name, version) not in _RELEASES:
        raise ValueError(f"No pinned release for {name} {version} on {platform.machine()}")
    url, checksum = _RELEASES[name, version]
    download = Path("/tmp/release")
    with urllib.request.urlopen(url, timeout=120) as response, download.open("wb") as dest:
        shutil.copyfileobj(response, dest)
    with download.open("rb") as src:
        if hashlib.file_digest(src, "sha512" if name == "agy" else "sha256").hexdigest() != checksum:
            raise ValueError(f"Invalid {name} release checksum")
    binary = PREFIX / "bin" / name
    binary.parent.mkdir()
    if name == "agy":
        with tarfile.open(download) as archive:
            (entry,) = (m for m in archive if m.isfile() and Path(m.name).name == "antigravity")
            data = archive.extractfile(entry)
            assert data is not None
            with binary.open("wb") as out:
                shutil.copyfileobj(data, out)
    else:
        shutil.copyfile(download, binary)
    binary.chmod(0o755)


if __name__ == "__main__":
    _, package, version = sys.argv
    if package in {"agy", "muse"}:
        standalone(package, version)
    else:
        subprocess.run(
            ["npm", "install", "--global", "--prefix", str(PREFIX), "--no-audit", "--no-fund", f"{package}@{version}"],
            stdout=sys.stderr,
            check=True,
        )
