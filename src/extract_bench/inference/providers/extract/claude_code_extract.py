"""Run Claude Code in Docker. The CLI terminal cost cross-checks the proxy bill."""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from extract_bench.inference.agents.pricing import claude_plan
from extract_bench.inference.agents.runtime import BASE_URL, Proxy, stream_proxy
from extract_bench.inference.cost_accounting import preserve_cost_on_error
from extract_bench.inference.cost_contract import (
    COST_PER_PAGE_USD,
    TOTAL_COST_USD,
    USAGE,
)
from extract_bench.inference.limits import execution_budget
from extract_bench.inference.providers.base import (
    Provider,
    ProviderConfigError,
    ProviderPermanentError,
    ProviderRateLimitError,
    ProviderTransientError,
)
from extract_bench.inference.providers.extract.agent_evidence import (
    agent_evidence_instruction,
    citations_from_agent_file,
    read_agent_citations_file,
)
from extract_bench.inference.providers.extract.cli_harness import CLAUDE_UPDATE_ENV, HARNESS_VERSION, CliHarness
from extract_bench.inference.providers.extract.direct_model_utils import (
    IMAGE_EXTENSIONS,
    add_additional_properties_false,
    normalize_extract_result,
    page_count,
)
from extract_bench.inference.providers.registry import register_provider
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import (
    InferenceRequest,
    InferenceResult,
    RawInferenceResult,
)
from extract_bench.schemas.product import ProductType

# Number of trailing stream-json events to keep in raw_output for debugging.
_TRACE_TAIL_EVENTS = 20

# Cap each logged Bash command so heredoc-embedded scripts / JSON dumps don't bloat
# raw.json (we log what the agent *runs*, not the full bodies).
_MAX_BASH_CMD_CHARS = 2000

# Substrings (in the result event's subtype/message) that classify a CLI error.
_RATE_LIMIT_KEYWORDS = ("rate limit", "rate_limit", "429", "quota")
_TRANSIENT_KEYWORDS = ("overloaded", "529", "503", "502", "504", "timeout", "timed out")

# The prompt is one argv string, and Linux caps one at 128 KiB (MAX_ARG_STRLEN);
# past it the exec fails with E2BIG before claude starts. A prompt over this size
# gets its schema moved to ./schema.json instead (see ``_stage_prompt``).
_MAX_INLINE_PROMPT_BYTES = 120_000
_SCHEMA_FILE_NAME = "schema.json"


@register_provider("claude_code_extract")
class ClaudeCodeExtractProvider(Provider):
    """Agentic extraction by shelling out to the Claude Code CLI (`claude -p`).

    Stages the document in a temp workdir, prompts the agent to read it and write
    ./output.json against the benchmark schema, and reads the extraction + cost
    back from the stream-json trace. Mirrors the pure-`claude -p` (no LlamaExtract
    skill) condition from agent_extract_experiments.
    """

    DEFAULT_MODEL = "claude-opus-4-8"
    retries_transient_errors = False  # one run per document (see module docstring)

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None):
        super().__init__(provider_name, base_config)
        self._model: str = self.base_config.get("model", self.DEFAULT_MODEL)
        # Cost controls (see module docstring):
        self._max_cost_usd: float | None = self.base_config.get("max_cost_usd")
        self._claude_bin: str = self.base_config.get("claude_bin", "claude")
        self._harness = CliHarness(
            "claude_code",
            self._claude_bin,
            self.base_config.get(HARNESS_VERSION),
        )
        self._extra_flags: list[str] = list(self.base_config.get("extra_flags", []))
        # Keep local hooks, skills and CLAUDE.md out of benchmark runs.
        self._bare: bool = bool(self.base_config.get("bare", True))
        # --effort: thinking/effort level (low|medium|high|xhigh|max). Sonnet runs
        # unbounded extended thinking at the CLI default and never converges on dense
        # docs within the wall-clock timeout; "low" makes it converge. None → omit
        # the flag (use the CLI default, which is what Opus runs at).
        self._effort: str | None = self.base_config.get("effort")
        self._additional_properties_false: bool = bool(self.base_config.get("additional_properties_false", True))
        self._evidence_mode: bool = bool(self.base_config.get("evidence_mode", False))
        self._non_zdr: bool = bool(self.base_config.get("non_zdr", False))
        if self._non_zdr:
            self._api_key = self.base_config.get("api_key") or os.getenv("ANTHROPIC_NON_ZDR_API_KEY")
            if not self._api_key:
                raise ProviderConfigError(
                    "ANTHROPIC_NON_ZDR_API_KEY environment variable not set "
                    "(required when non_zdr=true; falling back to a ZDR key would fail at request time)"
                )
        else:
            self._api_key = self.base_config.get("api_key") or os.getenv("ANTHROPIC_API_KEY")

    # ------------------------------------------------------------------
    # Schema + prompt + command construction
    # ------------------------------------------------------------------
    def _inference_proxy(self) -> Proxy:
        if self._api_key is None:
            raise ProviderConfigError("Claude Code requires an Anthropic API key")
        return stream_proxy(
            "https://api.anthropic.com/v1/messages",
            self._api_key,
            self._model,
            claude_plan(self._model),
            self._max_cost_usd,
        )

    def _prepare_schema(self, schema: dict[str, Any]) -> dict[str, Any]:
        if self._additional_properties_false:
            schema = add_additional_properties_false(schema)
        return schema

    def _build_prompt(self, schema: dict[str, Any], staged_name: str, schema_file: str | None = None) -> str:
        if schema_file is None:
            schema_json = json.dumps(schema, indent=2)
            schema_ask = (
                "Return a single JSON object conforming to this schema as your final answer:\n\n"
                f"```json\n{schema_json}\n```\n\n"
            )
        else:
            schema_ask = (
                f"Return a single JSON object conforming to the JSON schema in `./{schema_file}` "
                "as your final answer.\n\n"
            )
        evidence_rule = f"\n{agent_evidence_instruction()}" if self._evidence_mode else ""
        return (
            f"Extract structured data from the document file `./{staged_name}` in the current directory.\n\n"
            "Use only local file inspection and shell commands. Do not use web search, network calls, "
            "browser tools, or external services. Temporary scratch files inside the current directory are OK.\n\n"
            f"{schema_ask}"
            "Rules:\n"
            "- Use null for fields not present in the document.\n"
            "- For list/array fields, enumerate every relevant row visible in the document; never collapse rows.\n"
            "- For large regular tables, prefer writing and running a local script to parse/enumerate rows.\n"
            "- For forms, prefer direct field extraction from the document content.\n"
            "- Write the resulting JSON object to ./output.json and validate that it is valid JSON before stopping.\n"
            f"- Do not print the JSON to your assistant output.{evidence_rule}"
        )

    def _stage_prompt(self, schema: dict[str, Any], staged_name: str, workdir: Path) -> tuple[str, str]:
        """Return ``(prompt, schema_delivery)``; ``schema_delivery`` is ``inline`` or ``file``.

        Only a prompt too large for argv falls back to ``file``: the schema is
        written to ./schema.json and the prompt points there. Every other prompt
        is unchanged.
        """
        prompt = self._build_prompt(schema, staged_name)
        if len(prompt.encode("utf-8")) <= _MAX_INLINE_PROMPT_BYTES:
            return prompt, "inline"
        (workdir / _SCHEMA_FILE_NAME).write_text(json.dumps(schema, indent=2), encoding="utf-8")
        return self._build_prompt(schema, staged_name, schema_file=_SCHEMA_FILE_NAME), "file"

    def _build_cmd(self, prompt: str, mcp_config_path: Path) -> list[str]:
        cmd = [
            self._claude_bin,
            "--print",
            *(["--bare"] if self._bare else []),
            "--model",
            self._model,
            "--permission-mode",
            "bypassPermissions",
            "--output-format",
            "stream-json",
            "--verbose",
            "--no-session-persistence",
            "--strict-mcp-config",
            "--mcp-config",
            str(mcp_config_path),
            "--disallowedTools",
            "WebFetch WebSearch",
        ]
        # Bound thinking/effort when configured (Sonnet needs "low" to converge).
        if self._effort:
            cmd += ["--effort", str(self._effort)]
        # Native CLI hard dollar cap (deterministic spend backstop). CLI v2.1.x
        # has no --max-turns, so the loop is bounded by dollars instead.
        if self._max_cost_usd is not None:
            cmd += ["--max-budget-usd", str(self._max_cost_usd)]
        # Terminate option parsing before the positional prompt. Claude CLI
        # options such as --disallowedTools accept a variadic value list and
        # otherwise consume the prompt when no later option follows them.
        cmd += [*self._extra_flags, "--", prompt]
        return cmd

    @staticmethod
    def _parse_result_event(lines: list[str]) -> dict[str, Any] | None:
        """Return the last terminal ``{"type":"result"}`` event from the stream."""
        for line in reversed(lines):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and event.get("type") == "result":
                return event
        return None

    @staticmethod
    def _trace_tail(lines: list[str]) -> list[Any]:
        """Return the last few parsed events (or raw lines) for debugging."""
        tail: list[Any] = []
        for line in lines[-_TRACE_TAIL_EVENTS:]:
            try:
                tail.append(json.loads(line))
            except json.JSONDecodeError:
                tail.append(line)
        return tail

    @staticmethod
    def _tool_usage(lines: list[str]) -> dict[str, Any]:
        """Distill the agent's tool CALLS (never outputs) from the stream-json trace.

        Returns ``tool_counts`` (per tool-name totals across all tools) and
        ``bash_commands`` (every Bash command string, in order, each truncated to
        ``_MAX_BASH_CMD_CHARS``). Only ``tool_use`` blocks are read — tool *results*
        (file dumps, command stdout) are deliberately never logged, and long
        heredoc commands are capped, so this stays small. Lands in ``raw_output`` so
        it persists alongside ``<id>.raw.json``: an auditable record of what the
        agent ran on each document, without the bulky outputs.
        """
        tool_counts: dict[str, int] = {}
        bash_commands: list[str] = []
        for line in lines:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, dict) or event.get("type") != "assistant":
                continue
            for block in (event.get("message") or {}).get("content") or []:
                if not isinstance(block, dict) or block.get("type") != "tool_use":
                    continue
                name = str(block.get("name") or "")
                tool_counts[name] = tool_counts.get(name, 0) + 1
                if name == "Bash":
                    command = str((block.get("input") or {}).get("command") or "")
                    if len(command) > _MAX_BASH_CMD_CHARS:
                        command = command[:_MAX_BASH_CMD_CHARS] + f"...[+{len(command) - _MAX_BASH_CMD_CHARS} chars]"
                    bash_commands.append(command)
        return {"tool_counts": tool_counts, "bash_commands": bash_commands}

    def _raise_for_status(
        self,
        returncode: int,
        result_event: dict[str, Any] | None,
        lines: list[str],
        stderr_tail: str = "",
    ) -> None:
        """Classify CLI completion into the provider error hierarchy."""
        stderr_suffix = f" stderr: {stderr_tail}" if stderr_tail.strip() else ""
        if result_event is None:
            tail = self._trace_tail(lines)
            raise ProviderPermanentError(
                f"claude_code_extract: no terminal 'result' event in CLI output "
                f"(exit={returncode}). Trace tail: {tail}.{stderr_suffix}"
            )

        if result_event.get("is_error"):
            subtype = str(result_event.get("subtype") or "")
            message = str(result_event.get("result") or result_event.get("error") or "")
            lowered = f"{subtype} {message}".lower()
            if any(keyword in lowered for keyword in _RATE_LIMIT_KEYWORDS):
                raise ProviderRateLimitError(f"claude_code_extract rate-limited: {subtype or message}")
            if any(keyword in lowered for keyword in _TRANSIENT_KEYWORDS):
                raise ProviderTransientError(f"claude_code_extract transient CLI error: {subtype or message}")
            raise ProviderPermanentError(f"claude_code_extract CLI error: {subtype or message}")

        if returncode != 0:
            raise ProviderPermanentError(
                f"claude_code_extract: CLI exited {returncode} without an error result event.{stderr_suffix}"
            )

    @staticmethod
    def _read_output_json(workdir: Path) -> dict[str, Any]:
        output_path = workdir / "output.json"
        if not output_path.exists():
            raise ProviderPermanentError("claude_code_extract: CLI completed but ./output.json was not written.")
        try:
            data = json.loads(output_path.read_text())
        except json.JSONDecodeError as e:
            raise ProviderPermanentError(f"claude_code_extract: ./output.json is not valid JSON: {e}") from e
        if not isinstance(data, dict):
            raise ProviderPermanentError(
                f"claude_code_extract: ./output.json must be a JSON object, got {type(data).__name__}."
            )
        return data

    def _config_snapshot(self) -> dict[str, Any]:
        return {
            "model": self._model,
            HARNESS_VERSION: self._harness.version,
            "max_cost_usd": self._max_cost_usd,
            "bare": self._bare,
            "non_zdr": self._non_zdr,
            "effort": self._effort,
            "additional_properties_false": self._additional_properties_false,
            "evidence_mode": self._evidence_mode,
        }

    # ------------------------------------------------------------------
    # Provider API
    # ------------------------------------------------------------------
    def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        if request.product_type != ProductType.EXTRACT:
            raise ProviderPermanentError(
                f"{type(self).__name__} only supports EXTRACT product type, got {request.product_type}"
            )
        if not request.schema_override:
            raise ProviderPermanentError(
                "schema_override is required for EXTRACT product type. "
                "Provide a JSON schema in InferenceRequest.schema_override."
            )

        src = Path(request.source_file_path)
        if not src.exists():
            raise ProviderPermanentError(f"File not found: {src}")
        ext = src.suffix.lower()
        if ext != ".pdf" and ext not in IMAGE_EXTENSIONS:
            raise ProviderPermanentError(
                f"{type(self).__name__} supports PDFs and {set(IMAGE_EXTENSIONS)}, got {src.suffix}"
            )

        started_at = datetime.now()
        harness, isolated = self._harness.prepare_attempt(
            pipeline,
            request,
            self.base_config.get("isolated_image"),
        )
        schema = self._prepare_schema(request.schema_override)
        num_pages = page_count(src)

        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            staged_name = f"input{ext}"
            shutil.copy2(src, workdir / staged_name)
            mcp_config = workdir / "mcp_config.json"
            mcp_config.write_text('{"mcpServers": {}}')

            prompt, schema_delivery = self._stage_prompt(schema, staged_name, workdir)
            cmd = self._build_cmd(prompt, Path("/app/mcp_config.json"))
            execution_budget().remaining()
            lines: list[str] = []
            returncode, stderr_tail = isolated.run(
                proxy=self._inference_proxy(),
                cmd=cmd,
                env={
                    **CLAUDE_UPDATE_ENV,
                    "ANTHROPIC_API_KEY": "local-proxy",
                    "ANTHROPIC_BASE_URL": BASE_URL.removesuffix("/v1"),
                },
                prompt="",
                workdir=workdir,
                inputs=[staged_name, mcp_config.name] + ([_SCHEMA_FILE_NAME] if schema_delivery == "file" else []),
                home_files={},
                outputs=["output.json", "citations.json"] if self._evidence_mode else ["output.json"],
                lines=lines,
            )
            result_event = self._parse_result_event(lines)
            usage = result_event.get(USAGE, {}) if result_event is not None else {}
            if not isinstance(usage, dict):
                usage = {}
            terminal_cost = result_event.get(TOTAL_COST_USD) if result_event is not None else None
            cost_usd = (
                float(terminal_cost)
                if isinstance(terminal_cost, (int, float))
                and not isinstance(terminal_cost, bool)
                and math.isfinite(terminal_cost)
                and terminal_cost >= 0
                else None
            )
            accounting = isolated.ledger.report(cost_usd, usage, complete=cost_usd is not None)
            cost_usd = accounting["cost_usd"]
            with preserve_cost_on_error({**accounting, USAGE: usage}):
                self._raise_for_status(returncode, result_event, lines, stderr_tail)
                data = self._read_output_json(workdir)
                agent_citations = read_agent_citations_file(workdir / "citations.json") if self._evidence_mode else None

        completed_at = datetime.now()
        latency_ms = int((completed_at - started_at).total_seconds() * 1000)

        raw_output: dict[str, Any] = {
            "data": data,
            "harness": harness,
            "model": self._model,
            USAGE: usage,
            "num_pages": num_pages,
            "schema_delivery": schema_delivery,
            **accounting,
            COST_PER_PAGE_USD: (cost_usd / num_pages) if cost_usd is not None and num_pages else None,
            "cost_exceeded_budget": (
                self._max_cost_usd is not None and cost_usd is not None and cost_usd > self._max_cost_usd
            ),
            "_config": self._config_snapshot(),
            # Auditable record of what the agent actually ran (tools + every Bash
            # command), persisted with the raw.json.
            **self._tool_usage(lines),
            "_trace_tail": self._trace_tail(lines),
        }

        if self._evidence_mode:
            citations, evidence_stats = citations_from_agent_file(agent_citations, source="claude_code_evidence")
            raw_output["field_citations"] = [citation.model_dump() for citation in citations]
            raw_output["evidence_stats"] = evidence_stats.as_dict()

        return RawInferenceResult(
            request=request,
            pipeline=pipeline,
            pipeline_name=pipeline.pipeline_name,
            product_type=request.product_type,
            raw_output=raw_output,
            started_at=started_at,
            completed_at=completed_at,
            latency_in_ms=latency_ms,
        )

    def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:
        return normalize_extract_result(raw_result)
