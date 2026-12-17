"""Run Muse Code in Docker. Its export includes child calls omitted from run.usage."""

from __future__ import annotations

import json
import os
import re
import threading
import uuid
from pathlib import Path
from typing import Any

from extract_bench.inference.agents.pricing import MUSE_THRESHOLD, valid_cli_counts
from extract_bench.inference.agents.runtime import BASE_URL, HOME, IsolatedAgent, stream_proxy
from extract_bench.inference.providers.base import (
    ProviderConfigError,
    ProviderPermanentError,
    ProviderRateLimitError,
    ProviderTransientError,
)
from extract_bench.inference.providers.extract.cli_harness import HARNESS_VERSION, CliHarness
from extract_bench.inference.providers.extract.codex_code_extract import (
    _RATE_LIMIT_KEYWORDS,
    _TRANSIENT_KEYWORDS,
    CodexCodeExtractProvider,
)
from extract_bench.inference.providers.registry import register_provider

_META_ENV_KEY = "META_API_KEY"
# `muse --version` prints e.g. "Muse Code 1.4.28 (1.4.28-R10562.1)"; group 1 is the exact version.
_MUSE_VERSION_OUTPUT = re.compile(r"Muse Code ([0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?)(?: \([^)]*\))?")

# Synthetic event line carrying the per-call usage read from the session export.
_CALL_USAGE_RECORD = "bench.muse_call_usage"
_USAGE_KEYS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens")


def _call_usages_from_export(export: dict[str, Any]) -> list[dict[str, int]]:
    """One entry per model call: the export's provider-family usage attribution records."""
    calls: list[dict[str, int]] = []
    for record in export.get("events") or []:
        envelope = record.get("envelope") if isinstance(record, dict) else None
        payload = envelope.get("payload") if isinstance(envelope, dict) else None
        event = payload.get("event") if isinstance(payload, dict) else None
        if not isinstance(event, dict) or event.get("kind") != "goal_usage_attribution":
            continue
        attribution = event.get("record") or {}
        quantity = attribution.get("quantity") or {}
        if attribution.get("usage_family") != "provider" or quantity.get("unit") != "tokens":
            continue
        calls.append(
            {
                "input_tokens": quantity["input_tokens"],
                "cached_input_tokens": quantity.get("cached_tokens", 0),
                "output_tokens": quantity["output_tokens"],
                "reasoning_output_tokens": quantity.get("reasoning_tokens", 0),
            }
        )
    return calls


@register_provider("muse_code_extract")
class MuseCodeExtractProvider(CodexCodeExtractProvider):
    """Use the Muse Code CLI headless (``muse exec --json``) as the extraction agent."""

    DEFAULT_MODEL = "muse-ember-1.1"
    DEFAULT_MAX_MODEL_STEPS = 200

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None):
        cfg = dict(base_config or {})
        self._meta_api_key: str | None = cfg.pop("api_key", None) or os.getenv(_META_ENV_KEY)
        if not self._meta_api_key:
            raise ProviderConfigError(f"Meta API key is required for muse_code_extract. Set {_META_ENV_KEY}.")
        cfg.setdefault("model", self.DEFAULT_MODEL)
        self._muse_bin: str = cfg.get("muse_bin", "muse")
        self._max_model_steps: int = int(cfg.get("max_model_steps", self.DEFAULT_MAX_MODEL_STEPS))
        self._disable_reminders: bool = bool(cfg.get("disable_reminders", True))
        self._thread_state = threading.local()
        cfg["codex_bin"] = self._muse_bin
        super().__init__(provider_name, cfg)
        # The base builds a Codex harness; Muse Code has its own executable and version output.
        self._harness = CliHarness(
            "muse_code_extract",
            self._muse_bin,
            self.base_config.get(HARNESS_VERSION),
            version_pattern=_MUSE_VERSION_OUTPUT,
        )

    def _build_cmd(
        self,
        *,
        workdir: Path,
        last_message_path: Path,
        image_path: Path | None = None,
    ) -> list[str]:
        muse_home = HOME
        self._thread_state.session_id = str(uuid.uuid4())
        self._thread_state.prompt_path = str(muse_home / "prompt.txt")

        cmd = [
            self._muse_bin,
            "exec",
            "--json",
            # No approval prompts and no OS sandbox: run this in a container or VM.
            "--yolo",
            "--disable-web-tools",
            "--model",
            self._model,
            "--max-model-steps",
            str(self._max_model_steps),
            "--workspace",
            str(workdir),
            "--session-id",
            self._thread_state.session_id,
            "--prompt-file",
            self._thread_state.prompt_path,
        ]
        if self._reasoning_effort:
            cmd += ["--reasoning-effort", self._reasoning_effort]
        if self._disable_reminders:
            cmd.append("--disable-reminders")
        for override in self._config_overrides:
            cmd += ["-c", override]
        if image_path is not None:
            cmd += ["--image", str(image_path)]
        cmd.extend(self._extra_flags)
        # The proxy serves inference only. Pin the Ember profile locally so Muse
        # can resolve the requested effort even when catalog discovery fails.
        # https://dev.meta.ai/docs/muse-code/cloud-providers
        model = {
            "provider_id": "meta",
            "profile_id": "tbh",
            "model_id": self._model,
            "display_label": self._model,
            "context_limit": 1_007_997,
            "reasoning_effort_variants": [
                {"tier": tier} for tier in ("minimal", "low", "medium", "high", "xhigh", "max")
            ],
            "is_default": True,
        }
        transport = {"base_url": BASE_URL, "auth": "bearer"}
        cmd.extend(
            [
                "-c",
                f"endpoint_transport={json.dumps(transport)}",
                "-c",
                f"model_catalog={json.dumps([model])}",
            ]
        )
        return cmd

    def _run_isolated(
        self,
        isolated: IsolatedAgent,
        cmd: list[str],
        prompt: str,
        workdir: Path,
        staged_name: str,
        lines: list[str],
    ) -> tuple[int, str]:
        if self._meta_api_key is None:
            raise ProviderConfigError("Isolated Muse requires META_API_KEY")
        export = workdir / "session_export.json"
        # Run the export in the same private home. An unavailable native report
        # leaves the CLI status and the sidecar's request journal intact.
        wrapper = (
            'session=$1; shift; "$@"; status=$?; '
            '"$1" export --session "$session" --out /app/session_export.json >&2; exit "$status"'
        )
        code, stderr = isolated.run(
            proxy=stream_proxy(
                "https://api.meta.ai/v1/responses",
                self._meta_api_key,
                self._model,
                self._plan,
                self._max_cost_usd,
            ),
            cmd=["/bin/sh", "-c", wrapper, "muse-run", self._thread_state.session_id, *cmd],
            env={"MUSE_NO_AUTO_UPDATE": "1", _META_ENV_KEY: "local-proxy"},
            prompt="",
            workdir=workdir,
            inputs=[staged_name, "schema.json"],
            home_files={"prompt.txt": prompt},
            outputs=["output.json", export.name] + (["citations.json"] if self._evidence_mode else []),
            lines=lines,
        )
        try:
            calls = _call_usages_from_export(json.loads(export.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError, AttributeError, KeyError):
            lines.append(json.dumps({"payload_type": _CALL_USAGE_RECORD, "error": "invalid session export"}))
        else:
            lines.append(json.dumps({"payload_type": _CALL_USAGE_RECORD, "calls": calls}))
        return code, stderr

    @classmethod
    def _payloads(cls, lines: list[str], payload_type: str) -> list[dict[str, Any]]:
        return [
            event.get("payload") or {}
            for event in cls._json_events(lines)
            if event.get("payload_type") == payload_type and isinstance(event.get("payload") or {}, dict)
        ]

    @classmethod
    def _final_text(cls, lines: list[str]) -> str:
        terminals = cls._payloads(lines, "run.terminal.completed")
        return str(terminals[-1].get("text") or "") if terminals else ""

    def _usage_accounting(self, lines: list[str]) -> tuple[dict[str, int], bool, bool]:
        """Sum the export's per-call usage; ``long_context_*`` hold the calls over 200K input."""
        usage = dict.fromkeys(_USAGE_KEYS, 0)
        usage.update({f"long_context_{key}": 0 for key in _USAGE_KEYS})
        usage["calls"] = 0
        complete = True
        for event in self._json_events(lines):
            if event.get("payload_type") != _CALL_USAGE_RECORD:
                continue
            if "error" in event:
                complete = False
            for call in event.get("calls", []):
                if not isinstance(call, dict) or not valid_cli_counts(call):
                    complete = False
                    continue
                usage["calls"] += 1
                long_context = call.get("input_tokens", 0) > MUSE_THRESHOLD
                for key in _USAGE_KEYS:
                    usage[key] += int(call.get(key) or 0)
                    if long_context:
                        usage[f"long_context_{key}"] += int(call.get(key) or 0)
        usage["cache_write_input_tokens"] = 0
        usage["total_tokens"] = usage["input_tokens"] + usage["output_tokens"]
        observed = usage["calls"] > 0
        return usage, observed, observed and complete

    def _config_snapshot(self) -> dict[str, Any]:
        snapshot = super()._config_snapshot()
        for codex_only in ("sandbox", "disabled_features", "ignore_user_config", "ignore_rules"):
            snapshot.pop(codex_only, None)
        snapshot.update(
            {
                "provider": "muse_code_extract",
                "max_model_steps": self._max_model_steps,
                "disable_reminders": self._disable_reminders,
                "pricing_basis": "meta_api_standard",
                "long_context_threshold_tokens": MUSE_THRESHOLD,
            }
        )
        return snapshot

    @classmethod
    def _error_messages(cls, lines: list[str]) -> list[str]:
        messages: list[str] = []
        for event in cls._json_events(lines):
            payload_type = str(event.get("payload_type") or "")
            payload = event.get("payload") or {}
            if not isinstance(payload, dict) or payload_type == "run.terminal.completed":
                continue
            if payload_type.startswith("run.terminal.") or "error" in payload_type:
                text = payload.get("text") or payload.get("reason") or payload.get("message") or payload.get("error")
                if text:
                    messages.append(text if isinstance(text, str) else json.dumps(text))
        return messages

    @classmethod
    def _bash_results(cls, lines: list[str]) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for payload in cls._payloads(lines, "tool.result"):
            if (payload.get("correlation_facts") or {}).get("tool_name") != "bash":
                continue
            try:
                result = json.loads(payload.get("text") or "")
            except json.JSONDecodeError:
                result = {"output": payload.get("text")}
            results.append(result if isinstance(result, dict) else {"output": result})
        return results

    @classmethod
    def _command_execution_diagnostics(cls, lines: list[str]) -> dict[str, Any]:
        results = cls._bash_results(lines)
        failures = [result for result in results if result.get("exit_code") != 0]
        return {
            "completed": len(results),
            "succeeded": len(results) - len(failures),
            "failed": len(failures),
            "failures": [
                {
                    "command": failure.get("command"),
                    "exit_code": failure.get("exit_code"),
                    "output_tail": str(failure.get("output") or failure.get("stderr") or "")[-1000:],
                }
                for failure in failures[:5]
            ],
        }

    @classmethod
    def _assistant_messages(cls, lines: list[str]) -> list[dict[str, str]]:
        text = cls._final_text(lines)
        return [{"role": "assistant", "content": text}] if text else []

    @classmethod
    def _tool_trace_events(cls, lines: list[str]) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        for payload in cls._payloads(lines, "tool.result"):
            facts = payload.get("correlation_facts") or {}
            outcome = facts.get("outcome")
            tools.append(
                {
                    "name": str(facts.get("tool_name") or "tool"),
                    "input": None,
                    "output": payload.get("text"),
                    "metadata": {"call_id": payload.get("call_id"), "outcome": outcome},
                    "error": None if outcome == "success" else f"tool outcome {outcome}",
                }
            )
        return tools

    def _raise_for_sandbox_failures(self, lines: list[str]) -> None:
        """``--yolo`` runs without the CLI sandbox, so there is no sandbox failure to detect."""

    def _raise_for_status(self, returncode: int, lines: list[str], stderr_tail: str = "") -> None:
        if returncode == 0:
            return
        messages = self._error_messages(lines)
        message = messages[-1] if messages else stderr_tail
        lowered = message.lower()
        if any(keyword in lowered for keyword in _RATE_LIMIT_KEYWORDS):
            raise ProviderRateLimitError(f"muse_code_extract rate-limited: {message}")
        if any(keyword in lowered for keyword in _TRANSIENT_KEYWORDS):
            raise ProviderTransientError(f"muse_code_extract transient CLI error: {message}")
        raise ProviderPermanentError(f"muse_code_extract CLI exited {returncode}: {message}")
