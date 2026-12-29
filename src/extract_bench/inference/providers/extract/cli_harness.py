"""Exact CLI version checks and durable provenance for coding-agent attempts."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from extract_bench.inference.agents.runtime import (
    Installation,
    IsolatedAgent,
    ProxyHost,
    install_cli,
    pin_image,
    wire_path,
)
from extract_bench.inference.providers.base import Provider, ProviderConfigError
from extract_bench.inference.providers.extract.agent_evidence import (
    AgentEvidence,
    LocationModeValues,
    agent_evidence_instruction,
    citations_from_agent_file,
)
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest

HARNESS_VERSION = "harness_version"
EVIDENCE_MODE = "evidence_mode"
CONFIDENCE_MODE = "confidence_mode"
CLAUDE_UPDATE_ENV = {"DISABLE_AUTOUPDATER": "1", "DISABLE_UPDATES": "1"}
_EXACT_VERSION = r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?"
_VERSION_OUTPUT = re.compile(rf"(?:codex-cli )?({_EXACT_VERSION})(?: \(Claude Code\))?")


_CODEX = "@openai/codex"
_CODEX_OPTIONS = {
    "reasoning_effort",
    "extra_instructions",
    "input_price_per_1m",
    "cached_input_price_per_1m",
    "cache_write_price_per_1m",
    "output_price_per_1m",
}
_TRANSLATED = _CODEX_OPTIONS | {"base_url", "thinking_type", "max_tokens"}
_CHAT = {
    "enable_vision",
    "api_key_env",
    "extra_instructions",
    "input_price_per_1m",
    "cache_read_price_per_1m",
    "output_price_per_1m",
}
# Each entry binds the executable and its distribution to the variant fields
# accepted in a named pipeline definition. Runtime pins are separate.
AGENTS: dict[str, tuple[str, str, set[str]]] = {
    "claude_code_extract": ("claude", "@anthropic-ai/claude-code", {"effort", "non_zdr"}),
    "codex_code_extract": ("codex", _CODEX, _CODEX_OPTIONS),
    "codex_deepseek_extract": ("codex", _CODEX, _TRANSLATED),
    "codex_glm_extract": ("codex", _CODEX, _TRANSLATED),
    "gemini_cli_extract": ("gemini", "@google/gemini-cli", {"thinking_level"}),
    "agy_extract": ("agy", "agy", set()),
    "muse_code_extract": ("muse", "muse", {"reasoning_effort"}),
    "pi_extract": (
        "pi",
        "@earendil-works/pi-coding-agent",
        _CHAT | {"base_url", "provider_label", "context_window", "max_tokens", "reasoning_effort"},
    ),
    "codebuddy_extract": (
        "codebuddy",
        "@tencent-ai/codebuddy-code",
        _CHAT | {"vendor", "url", "max_input_tokens", "max_output_tokens"},
    ),
}


class CodingAgentProvider(Provider):
    version_pattern = _VERSION_OUTPUT

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None) -> None:
        super().__init__(provider_name, dict(base_config) if base_config is not None else {})
        executable, _, fields = AGENTS[provider_name]
        unknown = (
            self.base_config.keys() - fields - {"model", "api_key", EVIDENCE_MODE, CONFIDENCE_MODE, HARNESS_VERSION}
        )
        if len(unknown) > 0:
            raise ProviderConfigError(f"Unsupported {provider_name} settings: {', '.join(sorted(unknown))}")
        location = self.base_config.get(EVIDENCE_MODE, False)
        confidence = self.base_config.get(CONFIDENCE_MODE, False)
        self._evidence_config = {EVIDENCE_MODE: location}
        if isinstance(location, bool):
            location = LocationModeValues.BOX if location else LocationModeValues.NONE
        if location not in LocationModeValues.all_values():
            raise ProviderConfigError(f"Invalid evidence_mode: {location!r}")
        if not isinstance(confidence, bool):
            raise ProviderConfigError("confidence_mode must be a boolean")
        if confidence:
            self._evidence_config[CONFIDENCE_MODE] = True
        self._evidence = AgentEvidence(location=location, confidence=confidence)
        self._evidence_rule = f"\n{agent_evidence_instruction(mode=self._evidence)}" if self._evidence.enabled else ""
        self._harness = CliHarness(
            provider_name,
            executable,
            self.base_config.get(HARNESS_VERSION),
            version_pattern=self.version_pattern,
        )

    def _record_evidence(self, raw_output: dict[str, Any], entries: Any, *, source: str) -> None:
        if self._evidence.enabled:
            citations, stats = citations_from_agent_file(entries, source=source, mode=self._evidence)
            raw_output["field_citations"] = [citation.model_dump() for citation in citations]
            raw_output["evidence_stats"] = stats.as_dict()

    @contextmanager
    def install(self, pipeline: PipelineSpec, directory: Path) -> Generator[None]:
        """Share one verified installation across all concurrent documents in the run."""
        version = self._harness.version
        if version is None:
            raise ProviderConfigError("Coding agents require --harness_version")
        _, package, _ = AGENTS[self.provider_name]
        with install_cli(package, version) as installation:
            pin_image(
                directory,
                installation.image,
                version,
                settings=pipeline.model_dump(mode="json"),
                cli_sha256=installation.digest,
            )
            self._harness.installation = installation
            try:
                yield
            finally:
                self._harness.installation = None

    @staticmethod
    def _prepare_schema(schema: dict[str, Any]) -> dict[str, Any]:
        from extract_bench.inference.providers.extract.direct_model_utils import add_additional_properties_false

        return add_additional_properties_false(schema)


class CliHarness:
    installation: Installation | None = None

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
    ) -> tuple[Mapping[str, Any], IsolatedAgent]:
        if self.installation is None or self.version is None:
            raise ProviderConfigError("Coding agents require a managed installation and --harness_version")
        agent = IsolatedAgent(
            self.installation.image,
            request.artifact_dir,
            host=self._proxy_host,
            cli_container=self.installation.container,
        )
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
            "cli_sha256": self.installation.digest,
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
