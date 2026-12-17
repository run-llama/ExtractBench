"""Run Codex in Docker. Turn counters provide an independent usage estimate."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from extract_bench.inference.agents.pricing import cli_comparable, cli_estimate, codex_plan, valid_cli_counts
from extract_bench.inference.agents.runtime import BASE_URL, IsolatedAgent, Proxy, stream_proxy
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
    "bwrap: no permissions to create a new namespace",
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
    counts = {key: usage[key] for key in _CODEX_USAGE_KEYS if key in usage}
    if not valid_cli_counts(counts):
        return {}
    return counts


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
        self._harness = CliHarness(provider_name, self._codex_bin, self.base_config.get(HARNESS_VERSION))
        # Docker supplies the isolation boundary. Nested bubblewrap cannot create
        # its own Linux namespaces under the agent container's restrictions.
        self._sandbox = "danger-full-access"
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

        self._plan = codex_plan(provider_name, self._model, self.base_config)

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
        if self._api_key is None:
            raise ProviderConfigError("Codex requires CODEX_API_KEY")
        return stream_proxy(
            "https://api.openai.com/v1/responses",
            self._api_key,
            self._model,
            self._plan,
            self._max_cost_usd,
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

    @staticmethod
    def _read_stderr_tail(path: Path, max_chars: int = 4000) -> str:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return text[-max_chars:]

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
                "to create its namespace inside Docker."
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
        """Only legacy CLI estimates with an unambiguous price can be reconstructed from aggregates."""
        usage = raw_output.get(USAGE)
        if (
            "proxy" in raw_output
            or raw_output.get(RAW_COST_USAGE_OBSERVED) is False
            or not isinstance(usage, dict)
            or not valid_cli_counts(usage)
            or not cli_comparable(self._plan, usage)
        ):
            return
        estimate = self._estimate_cost_usd(usage)
        pages = raw_output.get("num_pages", 0)
        raw_output.update(
            cost_usd=estimate,
            cost_per_page_usd=estimate / pages if pages else None,
            cost_exceeded_budget=self._max_cost_usd is not None and estimate > self._max_cost_usd,
            pricing={f"{key}_price_per_1m": rate for key, rate in self._plan.rates.items()},
        )

    def _usage_accounting(self, lines: list[str]) -> tuple[dict[str, int], bool, bool]:
        """Token sums, whether billable usage was observed, and whether every call reported it."""
        return codex_usage_accounting(self._json_events(lines))

    def _estimate_cost_usd(self, usage: dict[str, int]) -> float:
        return cli_estimate(self._plan, usage)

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
            "usd_per_million": self._plan.rates,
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
            staged_path = workdir / staged_name
            schema_path = workdir / "schema.json"
            output_path = workdir / "output.json"
            last_message_path = workdir / "last_message.txt"
            shutil.copy2(src, staged_path)
            schema_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")

            prompt = self._build_prompt(schema, staged_name)
            image_path = staged_path if self._attach_images and ext in IMAGE_EXTENSIONS else None
            workspace = Path("/app")
            cmd = self._build_cmd(
                workdir=workspace,
                last_message_path=workspace / last_message_path.name,
                image_path=workspace / staged_name if image_path is not None else None,
            )
            execution_budget().remaining()
            lines: list[str] = []
            returncode: int | None = None
            stderr_tail = ""
            agent_citations: Any = None
            accounting: dict[str, Any] | None = None
            try:
                returncode, stderr_tail = self._run_isolated(
                    isolated,
                    cmd,
                    prompt,
                    workdir,
                    staged_name,
                    lines,
                )
                usage, usage_observed, cost_complete = self._usage_accounting(lines)
                accounting = isolated.ledger.report(
                    reported=self._estimate_cost_usd(usage) if usage_observed else None,
                    usage=usage,
                    complete=cost_complete and returncode == 0 and cli_comparable(self._plan, usage),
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
                    raise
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
        audit = accounting["proxy"]
        raw_output["pricing"] = {
            "usd_per_million": self._plan.rates,
            "request_tier": self._plan.request_tier,
            "session_threshold": self._plan.session_threshold,
            "long_context_applied": audit["session_uplift"] or audit["long_context_requests"] > 0,
        }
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
