"""Exact CLI version checks and durable provenance for coding-agent attempts."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from extract_bench.inference.agents.runtime import IsolatedAgent, ProxyHost, wire_path
from extract_bench.inference.providers.base import ProviderConfigError
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest

HARNESS_VERSION = "harness_version"
CLAUDE_UPDATE_ENV = {"DISABLE_AUTOUPDATER": "1", "DISABLE_UPDATES": "1"}
_EXACT_VERSION = r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?"
_VERSION_OUTPUT = re.compile(rf"(?:codex-cli )?({_EXACT_VERSION})(?: \(Claude Code\))?")


class CliHarness:
    def __init__(
        self,
        name: str,
        executable: str,
        version: str | None,
        *,
        version_pattern: re.Pattern[str] | None = None,
    ) -> None:
        if version is not None and (not isinstance(version, str) or re.fullmatch(_EXACT_VERSION, version) is None):
            raise ProviderConfigError(f"{HARNESS_VERSION} must be an exact version, such as 2.1.280")
        self.name = name
        self.executable = executable
        self.version = version
        # Matches the whole `--version` output; group 1 is the exact version.
        self.version_pattern = version_pattern or _VERSION_OUTPUT
        self._proxy_host = ProxyHost()

    @staticmethod
    def _persist(path: Path, record: Mapping[str, Any]) -> None:
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(record, stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)

    def prepare_attempt(
        self,
        pipeline: PipelineSpec,
        request: InferenceRequest,
        image: str | None,
    ) -> tuple[Mapping[str, Any], IsolatedAgent]:
        if image is None or self.version is None:
            raise ProviderConfigError("Coding agents require --isolated_image and --harness_version")
        agent = IsolatedAgent(image, request.artifact_dir, host=self._proxy_host)
        directory = agent.journal.parent / self.name
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{agent.name}.harness.json"
        record: dict[str, Any] = {
            "example_id": request.example_id,
            "pipeline_name": pipeline.pipeline_name,
            "recorded_at": datetime.now(UTC).isoformat(),
            "name": self.name,
            "executable": self.executable,
            "version": None,
            "requested_version": self.version,
            "image_id": agent.image,
            "journal": agent.journal.name,
            "wire_trace": wire_path(agent.journal).name,
        }
        self._persist(path, record)
        try:
            found = agent.probe(self.executable)
            match = self.version_pattern.fullmatch(found)
            if match is None:
                raise ProviderConfigError(f"Unrecognized {self.name} version output: {found!r}")
            record["version"] = match[1]
            if match[1] != self.version:
                raise ProviderConfigError(f"Expected pinned {self.name} version {self.version}, got {found!r}")
        except Exception as error:
            record["error"] = str(error)
            raise
        finally:
            self._persist(path, record)
        return record, agent
