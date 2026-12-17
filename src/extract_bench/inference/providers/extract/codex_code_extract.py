"""Agentic extraction provider that shells out to the Codex CLI (`codex exec`).

This mirrors the Claude Code extract provider's harness shape: each document is
copied into an isolated temporary workdir, the agent is asked to inspect that
local file with shell tools and write ``./output.json``, and the result is
normalized through the standard Extract output path. Direct runs estimate
cost from Codex's ``turn.completed.usage`` token counts. When a proxy records
requests, those counts serve only as a cross-check on the proxy bill.

Each document gets one run, with no time limit of its own: the runner does not retry
it, and only the run's per-file timeout stops it (the runner then kills the CLI via
``cancel``). A provider-side limit used to kill a run at 20 minutes and the runner
restarted the document from zero, while latency and cost kept only the last run.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from extract_bench.inference.agents.ledger import record_agent_cost
from extract_bench.inference.agents.runtime import BASE_URL, IsolatedAgent, Proxy, local_proxy, stream_proxy
from extract_bench.inference.cost_accounting import preserve_cost_on_error
from extract_bench.inference.cost_contract import (
    COST_PER_PAGE_USD,
    COST_USD,
    RAW_COST_USAGE_OBSERVED,
    USAGE,
)
from extract_bench.inference.limits import execution_budget
from extract_bench.inference.providers.base import (
    Provider,
    ProviderConfigError,
    ProviderError,
    ProviderPermanentError,
    ProviderRateLimitError,
    ProviderTransientError,
)
from extract_bench.inference.providers.extract.agent_evidence import (
    agent_evidence_instruction,
    citations_from_agent_file,
    read_agent_citations_file,
)
from extract_bench.inference.providers.extract.cli_harness import HARNESS_VERSION, CliHarness
from extract_bench.inference.providers.extract.direct_model_utils import (
    IMAGE_EXTENSIONS,
    add_additional_properties_false,
    force_all_properties_required,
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

_TRACE_TAIL_EVENTS = 20

_RATE_LIMIT_KEYWORDS = ("rate limit", "rate_limit", "429", "quota")
_TRANSIENT_KEYWORDS = ("overloaded", "high demand", "529", "503", "502", "504", "timeout", "timed out")
_SANDBOX_FAILURE_KEYWORDS = (
    "bwrap: creating new namespace failed",
    "max_user_namespaces",
    "max_mnt_namespaces",
)

_DEFAULT_DISABLED_FEATURES = (
    "plugins",
    "apps",
    "memories",
    "chronicle",
    "browser_use",
    "browser_use_external",
    "computer_use",
    "image_generation",
    "multi_agent",
    "workspace_dependencies",
)

# USD per million tokens (input, cached input, output); estimates use Codex CLI JSONL usage.
# Cached input is input/10 across the table (input/20 for gpt-6.1-sol and gpt-6.1-terra), matching
# OpenAI's cached-token discount.
_OPENAI_CODEX_PRICING_PER_M: dict[str, tuple[float, float, float]] = {
    "gpt-6-astra": (10.00, 1.00, 50.00),
    "gpt-6.1-sol": (2.00, 0.10, 10.00),
    "gpt-6.1-terra": (1.00, 0.05, 5.00),
    "gpt-6-sol": (2.00, 0.20, 10.00),
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-5.6-sol": (4.00, 0.40, 20.00),
    "gpt-5.6-terra": (2.00, 0.20, 12.00),
    "gpt-5.6-luna": (0.20, 0.02, 1.20),
    "gpt-5.5": (5.00, 0.50, 30.00),
    "gpt-5.4-mini": (0.75, 0.075, 4.50),
    "gpt-5.4-nano": (0.20, 0.02, 1.25),
    "gpt-5.4": (2.50, 0.25, 15.00),
}

# USD per million cache-write tokens (Codex's cache_write_input_tokens, a subset of
# the uncached input). A model absent here prices cache writes as uncached input.
_OPENAI_CODEX_CACHE_WRITE_PER_M: dict[str, float] = {
    "gpt-6-astra": 12.50,
    "gpt-6.1-sol": 2.50,
    "gpt-6.1-terra": 1.25,
    "gpt-6-sol": 2.50,
    "gpt-6-luna": 0.125,
}

_LONG_CONTEXT_THRESHOLD_TOKENS = 272_000
# GPT-6 and GPT-6.1 are absent: Codex caps gpt-6-astra/sol/luna/gpt-6.1-sol at
# model_context_window=258400, so no single request reaches OpenAI's per-request 272K threshold.
_LONG_CONTEXT_MODELS = ("gpt-5.6-sol", "gpt-5.5", "gpt-5.4")


_CODEX_USAGE_KEYS = (
    "input_tokens",
    "cached_input_tokens",
    "cache_write_input_tokens",
    "output_tokens",
    "reasoning_output_tokens",
)


def codex_turn_usage(event: Mapping[str, Any]) -> dict[str, int]:
    usage = event.get(USAGE)
    if event.get("type") != "turn.completed" or not isinstance(usage, dict):
        return {}
    return {key: value for key in _CODEX_USAGE_KEYS if type(value := usage.get(key)) is int and value >= 0}


def codex_usage_accounting(events: Iterable[Mapping[str, Any]]) -> tuple[dict[str, int], bool, bool]:
    """Return token sums, whether any billable usage was observed, and whether every turn reported it."""
    usage = dict.fromkeys(_CODEX_USAGE_KEYS, 0)
    observed = False
    complete = True
    open_turns = 0
    for event in events:
        event_type = event.get("type")
        if event_type == "turn.started":
            open_turns += 1
        elif event_type == "turn.failed":
            open_turns = max(0, open_turns - 1)
            complete = False
        elif event_type == "turn.completed":
            open_turns = max(0, open_turns - 1)
            valid = codex_turn_usage(event)
            observed = observed or "input_tokens" in valid or "output_tokens" in valid
            complete = complete and "input_tokens" in valid and "output_tokens" in valid
            if "input_tokens" in valid:
                usage["max_turn_input_tokens"] = max(usage.get("max_turn_input_tokens", 0), valid["input_tokens"])
            for key, value in valid.items():
                usage[key] += value
    usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
    return usage, observed, observed and complete and open_turns == 0


@register_provider("codex_code_extract")
class CodexCodeExtractProvider(Provider):
    """Agentic extraction by shelling out to the Codex CLI (`codex exec`)."""

    DEFAULT_MODEL = "gpt-5.4"
    retries_transient_errors = False  # one run per document (see module docstring)
    DEFAULT_MAX_COST_USD = 5.00

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None):
        super().__init__(provider_name, base_config)
        self._model: str = self.base_config.get("model", self.DEFAULT_MODEL)
        self._max_cost_usd: float | None = self.base_config.get("max_cost_usd", self.DEFAULT_MAX_COST_USD)
        self._codex_bin: str = self.base_config.get("codex_bin", "codex")
        self._translated = self.provider_name in {"codex_deepseek_extract", "codex_glm_extract"}
        self._harness = CliHarness(provider_name, self._codex_bin, self.base_config.get(HARNESS_VERSION))
        # SECURITY: the CLI runs on the host with `--ask-for-approval never`, so
        # `sandbox` is the only thing between a benchmark document and your machine.
        # `workspace-write` confines writes to the temp workdir. Treat benchmark PDFs
        # as untrusted input — prompt injection can drive the agent.
        self._sandbox: str = self.base_config.get("sandbox", "workspace-write")
        self._reasoning_effort: str | None = self.base_config.get("reasoning_effort", self.base_config.get("effort"))
        self._extra_flags: list[str] = list(self.base_config.get("extra_flags", []))
        self._config_overrides: list[str] = list(self.base_config.get("config_overrides", []))
        self._ignore_user_config: bool = bool(self.base_config.get("ignore_user_config", True))
        self._ignore_rules: bool = bool(self.base_config.get("ignore_rules", True))
        self._disabled_features: list[str] = list(self.base_config.get("disabled_features", _DEFAULT_DISABLED_FEATURES))
        self._attach_images: bool = bool(self.base_config.get("attach_images", True))
        self._require_shell_access: bool = bool(self.base_config.get("require_shell_access", True))
        # Optional pipeline-specific lines appended to the task prompt, e.g. to
        # tell a model whether this environment can display images to it.
        self._extra_instructions: str = str(self.base_config.get("extra_instructions") or "").strip()

        self._additional_properties_false: bool = bool(self.base_config.get("additional_properties_false", True))
        # Match claude_code_extract by default: preserve the benchmark schema's
        # own required fields instead of forcing every nullable/optional field
        # to be required. Direct model providers can still opt into this.
        self._all_properties_required: bool = bool(self.base_config.get("all_properties_required", False))
        self._evidence_mode: bool = bool(self.base_config.get("evidence_mode", False))

        self._api_key: str | None = self.base_config.get("api_key") or os.getenv("CODEX_API_KEY")
        self._codex_home: str | None = self.base_config.get("codex_home")

        default_input, default_cached_input, default_output = self._pricing_for_model(self._model)
        self._input_price_per_1m: float = float(self.base_config.get("input_price_per_1m", default_input))
        self._cached_input_price_per_1m: float = float(
            self.base_config.get("cached_input_price_per_1m", default_cached_input)
        )
        self._output_price_per_1m: float = float(self.base_config.get("output_price_per_1m", default_output))
        cache_write_matches = [
            (prefix, rate) for prefix, rate in _OPENAI_CODEX_CACHE_WRITE_PER_M.items() if self._model.startswith(prefix)
        ]
        default_cache_write = (
            max(cache_write_matches, key=lambda item: len(item[0]))[1]
            if cache_write_matches
            else self._input_price_per_1m
        )
        self._cache_write_price_per_1m: float = float(
            self.base_config.get("cache_write_price_per_1m", default_cache_write)
        )

        self._procs: dict[str, subprocess.Popen[str]] = {}
        self._procs_lock = threading.Lock()

    @staticmethod
    def _pricing_for_model(model: str) -> tuple[float, float, float]:
        matches = [(prefix, rates) for prefix, rates in _OPENAI_CODEX_PRICING_PER_M.items() if model.startswith(prefix)]
        return max(matches, key=lambda item: len(item[0]))[1] if matches else (0.0, 0.0, 0.0)

    @staticmethod
    def _has_long_context_tier(model: str) -> bool:
        return any(model == prefix or model.startswith(f"{prefix}-") for prefix in _LONG_CONTEXT_MODELS)

    @classmethod
    def _uses_long_context_pricing(cls, model: str, usage: dict[str, int]) -> bool:
        """OpenAI applies a full-session uplift above the 272K input-token threshold."""
        if not cls._has_long_context_tier(model):
            return False
        # Direct CLI accounting only exposes turn totals. Legacy artifacts
        # predate the peak-turn counter and retain their original estimate.
        return usage.get("max_turn_input_tokens", usage.get("input_tokens", 0)) > _LONG_CONTEXT_THRESHOLD_TOKENS

    def _prepare_schema(self, schema: dict[str, Any]) -> dict[str, Any]:
        if self._additional_properties_false:
            schema = add_additional_properties_false(schema)
        if self._all_properties_required:
            schema = force_all_properties_required(schema)
        return schema

    def _build_prompt(self, schema: dict[str, Any], staged_name: str) -> str:
        schema_json = json.dumps(schema, indent=2)
        evidence_rule = f"\n{agent_evidence_instruction()}" if self._evidence_mode else ""
        return (
            f"Extract structured data from the document file `./{staged_name}` in the current directory.\n\n"
            "Use only local file inspection and shell commands. Do not use web search, network calls, "
            "browser tools, or external services. Temporary scratch files inside the current directory are OK.\n\n"
            "Return a single JSON object conforming to this schema as your final answer:\n\n"
            f"```json\n{schema_json}\n```\n\n"
            "Rules:\n"
            "- Use null for fields not present in the document.\n"
            "- For list/array fields, enumerate every relevant row visible in the document; never collapse rows.\n"
            "- For large regular tables, prefer writing and running a local script to parse/enumerate rows.\n"
            "- For forms, prefer direct field extraction from the document content.\n"
            "- Write the resulting JSON object to ./output.json and validate that it is valid JSON before stopping.\n"
            f"- Do not print the JSON to your assistant output.{evidence_rule}"
            + (f"\n\n{self._extra_instructions}" if self._extra_instructions else "")
        )

    def _build_cmd(
        self,
        *,
        workdir: Path,
        last_message_path: Path,
        image_path: Path | None = None,
    ) -> list[str]:
        cmd = [
            self._codex_bin,
            "--ask-for-approval",
            "never",
            "--sandbox",
            self._sandbox,
            "--cd",
            str(workdir),
        ]
        for feature in self._disabled_features:
            cmd += ["--disable", feature]

        cmd += [
            "exec",
            "--json",
            "--ephemeral",
            "--skip-git-repo-check",
            "--model",
            self._model,
        ]
        if self._ignore_user_config:
            cmd.append("--ignore-user-config")
        if self._ignore_rules:
            cmd.append("--ignore-rules")
        if self._reasoning_effort:
            cmd += ["-c", f'model_reasoning_effort="{self._reasoning_effort}"']
        for override in self._config_overrides:
            cmd += ["-c", override]
        if image_path is not None:
            cmd += ["--image", str(image_path)]
        cmd += ["-c", "check_for_update_on_startup=false"]
        cmd += ["--output-last-message", str(last_message_path), *self._extra_flags]
        # Hosted search can run on the model endpoint even in an isolated container.
        cmd += ["-c", 'web_search="disabled"', "-"]
        return cmd

    @staticmethod
    def _configure_gateway(cmd: list[str], base_url: str) -> None:
        # A custom HTTP provider keeps model traffic on the Responses SSE route.
        for setting in (
            'model_provider="metered"',
            'model_providers.metered.name="Metered"',
            f'model_providers.metered.base_url="{base_url}"',
            'model_providers.metered.env_key="CODEX_API_KEY"',
            'model_providers.metered.wire_api="responses"',
            "model_providers.metered.supports_websockets=false",
        ):
            cmd[-1:-1] = ["-c", setting]

    def _inference_proxy(self) -> Proxy:
        if self.provider_name != "codex_code_extract" or self._api_key is None or self._input_price_per_1m <= 0:
            raise ProviderConfigError("Isolated Codex requires a priced OpenAI model and CODEX_API_KEY")
        long_context = self._has_long_context_tier(self._model)
        return stream_proxy(
            "https://api.openai.com/v1/responses",
            self._api_key,
            self._model,
            {
                "input": self._input_price_per_1m,
                "cached": self._cached_input_price_per_1m,
                "write": self._cache_write_price_per_1m,
                "output": self._output_price_per_1m,
            },
            self._max_cost_usd,
            session_threshold=_LONG_CONTEXT_THRESHOLD_TOKENS if long_context else None,
        )

    def _run_isolated(
        self,
        isolated: IsolatedAgent,
        cmd: list[str],
        prompt: str,
        workdir: Path,
        staged_name: str,
        lines: list[str],
    ) -> tuple[int, str]:
        self._configure_gateway(cmd, BASE_URL)
        return isolated.run(
            proxy=self._inference_proxy(),
            cmd=cmd,
            env={"CODEX_API_KEY": "local-proxy"},
            prompt=prompt,
            workdir=workdir,
            inputs=[staged_name, "schema.json"],
            home_files={},
            outputs=["output.json", "last_message.txt"] + (["citations.json"] if self._evidence_mode else []),
            lines=lines,
        )

    def _run_cli(
        self,
        cmd: list[str],
        prompt: str,
        workdir: Path,
        example_id: str,
        lines: list[str],
    ) -> tuple[int, str]:
        env = {"PATH": os.environ["PATH"], "HOME": str(workdir)} if self._translated else {**os.environ}
        env.update(self._extra_subprocess_env())
        if self._translated:
            env.update(CODEX_API_KEY="local-proxy", CODEX_HOME=str(workdir / ".codex-home"))
            Path(env["CODEX_HOME"]).mkdir(exist_ok=True)
        elif self._api_key:
            env["CODEX_API_KEY"] = self._api_key
        if self._codex_home:
            env["CODEX_HOME"] = self._codex_home

        stderr_path = workdir / "codex_stderr.log"
        try:
            errf: Any = open(stderr_path, "w", encoding="utf-8")
        except OSError:
            errf = None

        try:
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(workdir),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=errf if errf is not None else subprocess.DEVNULL,
                    text=True,
                    env=env,
                )
            except FileNotFoundError as e:
                raise ProviderConfigError(
                    f"Codex CLI not found (tried '{self._codex_bin}'). Install Codex and ensure it is on PATH: {e}"
                ) from e

            with self._procs_lock:
                self._procs[example_id] = proc

            try:
                if proc.stdin is not None:
                    try:
                        proc.stdin.write(prompt)
                        proc.stdin.close()
                    except BrokenPipeError:
                        pass

                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    line = raw_line.rstrip("\n")
                    if line:
                        lines.append(line)

                proc.wait()
            finally:
                with self._procs_lock:
                    self._procs.pop(example_id, None)

            return int(proc.returncode if proc.returncode is not None else 0), self._read_stderr_tail(stderr_path)
        finally:
            if errf is not None:
                errf.close()

    def _extra_subprocess_env(self) -> dict[str, str]:
        return {}

    @staticmethod
    def _read_stderr_tail(path: Path, max_chars: int = 4000) -> str:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return text[-max_chars:]

    @staticmethod
    def _terminate(proc: subprocess.Popen[str]) -> None:
        if proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    @staticmethod
    def _json_events(lines: list[str]) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        for line in lines:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict):
                events.append(event)
        return events

    @staticmethod
    def _trace_tail(lines: list[str]) -> list[Any]:
        tail: list[Any] = []
        for line in lines[-_TRACE_TAIL_EVENTS:]:
            try:
                tail.append(json.loads(line))
            except json.JSONDecodeError:
                tail.append(line)
        return tail

    @classmethod
    def _error_messages(cls, lines: list[str]) -> list[str]:
        messages: list[str] = []
        for event in cls._json_events(lines):
            if event.get("type") == "error":
                message = event.get("message")
                if isinstance(message, str) and message:
                    messages.append(message)
                continue
            if event.get("type") == "turn.failed":
                error = event.get("error")
                if isinstance(error, dict):
                    message = error.get("message")
                    if isinstance(message, str) and message:
                        messages.append(message)
                continue
            item = event.get("item")
            if not isinstance(item, dict) or item.get("type") != "error":
                continue
            message = item.get("message")
            if isinstance(message, str) and message:
                messages.append(message)
        return messages

    @classmethod
    def _command_execution_diagnostics(cls, lines: list[str]) -> dict[str, Any]:
        diagnostics: dict[str, Any] = {
            "completed": 0,
            "succeeded": 0,
            "failed": 0,
            "failures": [],
        }
        failures: list[dict[str, Any]] = []
        for event in cls._json_events(lines):
            if event.get("type") != "item.completed":
                continue
            item = event.get("item")
            if not isinstance(item, dict) or item.get("type") != "command_execution":
                continue
            diagnostics["completed"] += 1
            exit_code = item.get("exit_code")
            if exit_code == 0:
                diagnostics["succeeded"] += 1
                continue
            diagnostics["failed"] += 1
            output = item.get("aggregated_output")
            failures.append(
                {
                    "command": item.get("command"),
                    "exit_code": exit_code,
                    "status": item.get("status"),
                    "output_tail": output[-1000:] if isinstance(output, str) else None,
                }
            )
        diagnostics["failures"] = failures[:5]
        return diagnostics

    @classmethod
    def _assistant_messages(cls, lines: list[str]) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        for event in cls._json_events(lines):
            if event.get("type") != "item.completed":
                continue
            item = event.get("item")
            if not isinstance(item, dict) or item.get("type") != "agent_message":
                continue
            text = item.get("text")
            if isinstance(text, str) and text:
                messages.append({"role": "assistant", "content": text})
        return messages

    @classmethod
    def _tool_trace_events(cls, lines: list[str]) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        for event in cls._json_events(lines):
            if event.get("type") != "item.completed":
                continue
            item = event.get("item")
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "command_execution":
                exit_code = item.get("exit_code")
                tools.append(
                    {
                        "name": "command_execution",
                        "input": {"command": item.get("command")},
                        "output": item.get("aggregated_output"),
                        "metadata": {
                            "item_id": item.get("id"),
                            "status": item.get("status"),
                            "exit_code": exit_code,
                        },
                        "error": (
                            f"command exited {exit_code}" if isinstance(exit_code, int) and exit_code != 0 else None
                        ),
                    }
                )
            elif item_type == "mcp_tool_call":
                status = item.get("status")
                error = item.get("error")
                result = item["result"] if "result" in item else item.get("output")
                tools.append(
                    {
                        "name": str(item.get("tool") or item.get("name") or item_type),
                        "input": item.get("arguments") or item.get("input"),
                        "output": result,
                        "metadata": {
                            "item_id": item.get("id"),
                            "server": item.get("server"),
                            "status": status,
                        },
                        "error": str(error) if error else ("MCP tool call failed" if status == "failed" else None),
                    }
                )
        return tools

    def _raise_for_sandbox_failures(self, lines: list[str]) -> None:
        if not self._require_shell_access:
            return
        diagnostics = self._command_execution_diagnostics(lines)
        if diagnostics["completed"] == 0 or diagnostics["succeeded"] > 0:
            return
        failure_text = "\n".join(
            str(failure.get("output_tail") or "") for failure in diagnostics["failures"] if isinstance(failure, dict)
        ).lower()
        if any(keyword in failure_text for keyword in _SANDBOX_FAILURE_KEYWORDS):
            raise ProviderTransientError(
                "codex_code_extract could not execute local shell commands because the Codex CLI sandbox failed "
                "to create its namespace. Configure this pipeline with sandbox='danger-full-access' on externally "
                "sandboxed benchmark workers."
            )

    def _raise_for_status(self, returncode: int, lines: list[str], stderr_tail: str = "") -> None:
        if returncode == 0:
            return
        messages = self._error_messages(lines)
        message = messages[-1] if messages else stderr_tail
        lowered = message.lower()
        if any(keyword in lowered for keyword in _RATE_LIMIT_KEYWORDS):
            raise ProviderRateLimitError(f"codex_code_extract rate-limited: {message}")
        if any(keyword in lowered for keyword in _TRANSIENT_KEYWORDS):
            raise ProviderTransientError(f"codex_code_extract transient CLI error: {message}")
        raise ProviderPermanentError(f"codex_code_extract CLI exited {returncode}: {message}")

    @staticmethod
    def _read_output_json(output_path: Path) -> dict[str, Any]:
        if not output_path.exists():
            raise ProviderPermanentError("codex_code_extract: CLI completed but final output JSON was not written.")
        try:
            data = json.loads(output_path.read_text())
        except json.JSONDecodeError as e:
            raise ProviderPermanentError(f"codex_code_extract: final output is not valid JSON: {e}") from e
        if not isinstance(data, dict):
            raise ProviderPermanentError(
                f"codex_code_extract: final output must be a JSON object, got {type(data).__name__}."
            )
        return data

    def _failure_debug_payload(
        self,
        *,
        lines: list[str],
        stderr_tail: str,
        last_message_path: Path,
        output_path: Path,
        returncode: int | None,
        cmd: list[str],
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "returncode": returncode,
            "stderr_tail": stderr_tail,
            "last_message": self._read_stderr_tail(last_message_path),
            "trace_jsonl_lines": lines,
            "trace_tail": self._trace_tail(lines),
            "command_execution": self._command_execution_diagnostics(lines),
            "config": self._config_snapshot(),
            "cmd": cmd,
        }
        if output_path.exists():
            output_text = self._read_stderr_tail(output_path, max_chars=100_000)
            payload["output_text_tail"] = output_text
            try:
                payload["output_json"] = json.loads(output_path.read_text())
            except json.JSONDecodeError:
                pass
        return payload

    def recompute_cost(self, raw_output: dict[str, Any]) -> None:
        """Re-derive the cost keys from the recorded usage and the current table.

        Cost is estimated post-hoc from the Codex usage event, never reported by
        the CLI, so it is a derived value: this is the override of the generic
        re-pricing seam (see ``Provider.recompute_cost``). Everything is read back
        off ``raw_output``, so a saved ``.raw.json`` re-prices on
        ``extract-bench inference renormalize`` with no Codex calls. An artifact
        with no usage predates token accounting; re-pricing it would overwrite a
        real number with a zero, so leave it.
        """
        # A saved request bill is authoritative. CLI totals may describe a subset of calls.
        if "proxy" in raw_output:
            return
        usage = raw_output.get("usage")
        if not isinstance(usage, dict):
            return
        cost_usd = self._estimate_cost_usd(usage) if raw_output.get(RAW_COST_USAGE_OBSERVED) is not False else None
        num_pages = raw_output.get("num_pages") or 0
        raw_output[COST_USD] = cost_usd
        raw_output[COST_PER_PAGE_USD] = (cost_usd / num_pages) if cost_usd is not None and num_pages else None
        raw_output["pricing"] = self._pricing_snapshot(usage)
        raw_output["cost_exceeded_budget"] = (
            self._max_cost_usd is not None and cost_usd is not None and cost_usd > self._max_cost_usd
        )

    def _usage_accounting(self, lines: list[str]) -> tuple[dict[str, int], bool, bool]:
        """Token sums, whether billable usage was observed, and whether every call reported it."""
        return codex_usage_accounting(self._json_events(lines))

    def _estimate_cost_usd(self, usage: dict[str, int]) -> float:
        input_tokens = int(usage.get("input_tokens", 0) or 0)
        cached_input_tokens = int(usage.get("cached_input_tokens", 0) or 0)
        output_tokens = int(usage.get("output_tokens", 0) or 0)
        uncached_input_tokens = max(0, input_tokens - cached_input_tokens)
        cache_write_tokens = min(int(usage.get("cache_write_input_tokens", 0) or 0), uncached_input_tokens)
        input_rate = self._input_price_per_1m
        cached_input_rate = self._cached_input_price_per_1m
        cache_write_rate = self._cache_write_price_per_1m
        output_rate = self._output_price_per_1m
        if self._uses_long_context_pricing(self._model, usage):
            input_rate *= 2
            cached_input_rate *= 2
            cache_write_rate *= 2
            output_rate *= 1.5
        return (
            (uncached_input_tokens - cache_write_tokens) / 1_000_000 * input_rate
            + cache_write_tokens / 1_000_000 * cache_write_rate
            + cached_input_tokens / 1_000_000 * cached_input_rate
            + output_tokens / 1_000_000 * output_rate
        )

    def _pricing_snapshot(self, usage: dict[str, int]) -> dict[str, Any]:
        return self._codex_rates(self._uses_long_context_pricing(self._model, usage))

    def _codex_rates(self, long_context: bool) -> dict[str, Any]:
        input_rate = self._input_price_per_1m * (2 if long_context else 1)
        cached_input_rate = self._cached_input_price_per_1m * (2 if long_context else 1)
        cache_write_rate = self._cache_write_price_per_1m * (2 if long_context else 1)
        output_rate = self._output_price_per_1m * (1.5 if long_context else 1)
        return {
            "pricing_basis": "openai_api_standard",
            "long_context_applied": long_context,
            "long_context_threshold_tokens": _LONG_CONTEXT_THRESHOLD_TOKENS,
            "input_price_per_1m": input_rate,
            "cached_input_price_per_1m": cached_input_rate,
            "cache_write_price_per_1m": cache_write_rate,
            "output_price_per_1m": output_rate,
        }

    def _config_snapshot(self) -> dict[str, Any]:
        return {
            HARNESS_VERSION: self._harness.version,
            "model": self._model,
            "max_cost_usd": self._max_cost_usd,
            "sandbox": self._sandbox,
            "reasoning_effort": self._reasoning_effort,
            "disabled_features": self._disabled_features,
            "require_shell_access": self._require_shell_access,
            "ignore_user_config": self._ignore_user_config,
            "ignore_rules": self._ignore_rules,
            "attach_images": self._attach_images,
            "additional_properties_false": self._additional_properties_false,
            "all_properties_required": self._all_properties_required,
            "evidence_mode": self._evidence_mode,
            "input_price_per_1m": self._input_price_per_1m,
            "cached_input_price_per_1m": self._cached_input_price_per_1m,
            "cache_write_price_per_1m": self._cache_write_price_per_1m,
            "output_price_per_1m": self._output_price_per_1m,
            "pricing_basis": "openai_api_standard",
            "long_context_threshold_tokens": _LONG_CONTEXT_THRESHOLD_TOKENS,
        }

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
        harness, isolated, journal = self._harness.prepare_attempt(
            pipeline,
            request,
            self.base_config.get("isolated_image"),
            local=self._translated,
        )
        schema = self._prepare_schema(request.schema_override)
        num_pages = page_count(src)

        with tempfile.TemporaryDirectory() as tmp:
            workdir = Path(tmp)
            staged_name = f"input{ext}"
            staged_path = workdir / staged_name
            schema_path = workdir / "schema.json"
            output_path = workdir / "output.json"
            last_message_path = workdir / "last_message.txt"
            shutil.copy2(src, staged_path)
            schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")

            prompt = self._build_prompt(schema, staged_name)
            image_path = staged_path if self._attach_images and ext in IMAGE_EXTENSIONS else None
            workspace = workdir if isolated is None else Path("/app")
            cmd = self._build_cmd(
                workdir=workspace,
                last_message_path=workspace / last_message_path.name,
                image_path=workspace / staged_name if image_path is not None else None,
            )
            cmd[0] = harness["executable"]
            execution_budget().remaining()
            lines: list[str] = []
            returncode: int | None = None
            stderr_tail = ""
            agent_citations: Any = None
            accounting: dict[str, Any] | None = None
            try:
                if isolated is None and journal is not None:
                    with local_proxy(self._inference_proxy(), journal) as base:
                        self._configure_gateway(cmd, base + "/v1")
                        returncode, stderr_tail = self._run_cli(cmd, prompt, workdir, request.example_id, lines)
                elif isolated is None:
                    returncode, stderr_tail = self._run_cli(cmd, prompt, workdir, request.example_id, lines)
                else:
                    returncode, stderr_tail = self._run_isolated(
                        isolated,
                        cmd,
                        prompt,
                        workdir,
                        staged_name,
                        lines,
                    )
                usage, usage_observed, cost_complete = self._usage_accounting(lines)
                accounting = record_agent_cost(
                    journal,
                    reported=self._estimate_cost_usd(usage) if usage_observed else None,
                    usage=usage,
                    complete=cost_complete and returncode == 0,
                )
                self._raise_for_status(returncode, lines, stderr_tail)
                self._raise_for_sandbox_failures(lines)
                data = self._read_output_json(output_path)
                if self._evidence_mode:
                    agent_citations = read_agent_citations_file(workdir / "citations.json")
                last_message_tail = self._read_stderr_tail(last_message_path)
            except ProviderError as exc:
                payload = self._failure_debug_payload(
                    lines=lines,
                    stderr_tail=stderr_tail,
                    last_message_path=last_message_path,
                    output_path=output_path,
                    returncode=returncode,
                    cmd=cmd,
                )
                if isinstance(exc.debug_payload, dict):
                    payload.update(exc.debug_payload)
                exc.debug_payload = payload
                if accounting is None:
                    usage, usage_observed, _ = self._usage_accounting(lines)
                    accounting = record_agent_cost(
                        journal,
                        reported=self._estimate_cost_usd(usage) if usage_observed else None,
                        usage=usage,
                        complete=False,
                    )
                with preserve_cost_on_error({**accounting, USAGE: usage}):
                    raise

        completed_at = datetime.now()
        latency_ms = int((completed_at - started_at).total_seconds() * 1000)

        raw_output: dict[str, Any] = {
            "data": data,
            "harness": harness,
            "model": self._model,
            USAGE: usage,
            RAW_COST_USAGE_OBSERVED: accounting[COST_USD] is not None,
            **accounting,
            "num_pages": num_pages,
            "_config": self._config_snapshot(),
            "_command_execution": self._command_execution_diagnostics(lines),
            "_last_message_tail": last_message_tail,
            "_trace_tail": self._trace_tail(lines),
            "_codex_artifacts": {
                "output_json": data,
                "trace_jsonl_lines": lines,
                "stderr_tail": stderr_tail,
                "last_message": last_message_tail,
            },
        }

        cost = accounting[COST_USD]
        raw_output[COST_PER_PAGE_USD] = cost / num_pages if cost is not None and num_pages > 0 else None
        # A CLI turn can span multiple requests. Describe the tier actually
        # charged by the proxy, keeping the CLI estimate independent.
        if journal is not None and self.provider_name == "codex_code_extract":
            raw_output["pricing"] = self._codex_rates(accounting["proxy"]["session_uplift"])
        else:
            raw_output["pricing"] = self._pricing_snapshot(usage)
        raw_output["cost_exceeded_budget"] = (
            self._max_cost_usd is not None and cost is not None and cost > self._max_cost_usd
        )

        if self._evidence_mode:
            citations, evidence_stats = citations_from_agent_file(agent_citations, source="codex_code_evidence")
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

    def cancel(self, example_id: str) -> bool:
        probe_cancelled = self._harness.cancel(example_id)
        with self._procs_lock:
            proc = self._procs.get(example_id)
        if proc is None:
            return probe_cancelled
        self._terminate(proc)
        return True
