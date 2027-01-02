"""Codex extraction via the shared Responses-to-Chat protocol adapter."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any, ClassVar

from extract_bench.inference.agents.runtime import Proxy, stream_proxy
from extract_bench.inference.providers.base import ProviderConfigError
from extract_bench.inference.providers.extract.codex_code_extract import CodexCodeExtractProvider
from extract_bench.inference.providers.registry import register_provider
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest, RawInferenceResult
from extract_bench.utils.model_prices import (
    DEEPSEEK_CODEX_ROUTES,
    DEEPSEEK_FLASH_MODEL,
    DEEPSEEK_LEGACY_FLASH,
    GLM_CODEX_ROUTES,
    GLM_MODEL,
    CodexRoute,
)


class _TranslatedCodex(CodexCodeExtractProvider):
    DEFAULT_MAX_TOKENS = None
    vendor: str
    routes: ClassVar[Mapping[str, CodexRoute]]
    context_window: int

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None) -> None:
        cfg = dict(base_config or {})
        model = cfg.get("model", self.DEFAULT_MODEL)
        try:
            self._route = self.routes[model]
        except KeyError as exc:
            raise ProviderConfigError(f"Unsupported {provider_name} model: {model}") from exc
        env = self._route.key_env
        api_key = cfg.pop("api_key", None)
        key = cfg.pop(env.lower(), None) or api_key or os.getenv(env)
        if not key:
            raise ProviderConfigError(f"{env} is required for {provider_name}")
        self._base_url = cfg.get("base_url", self._route.base_url).rstrip("/")
        self._thinking = cfg.get("thinking_type")
        self._max_tokens = cfg.get("max_tokens")
        self._effort = cfg.get("reasoning_effort")
        super().__init__(provider_name, {**cfg, "model": model})
        self._upstream_key: str = key

    def _inference_proxy(self) -> Proxy:
        params: dict[str, Any] = {}
        if self._max_tokens is not None:
            params["max_tokens"] = int(self._max_tokens)
        if self._effort is not None:
            params["reasoning_effort"] = self._effort
        if self.vendor == "deepseek" and self._thinking is not None and "fireworks.ai" not in self._base_url:
            params["thinking"] = {"type": self._thinking}
        return stream_proxy(
            self._base_url + "/chat/completions",
            self._upstream_key,
            self._model,
            self._plan,
            translation={
                "parameters": params,
                "model": self._model,
                "response_model": DEEPSEEK_FLASH_MODEL if self._model == DEEPSEEK_LEGACY_FLASH else self._model,
                "context_window": self.context_window,
                "comp_hash": self._route.comp_hash,
                "display_name": f"{self._route.title} Proxy",
                "description": f"{self._route.title} via the Codex Responses proxy.",
            },
        )

    def _config_snapshot(self) -> dict[str, Any]:
        return {
            **super()._config_snapshot(),
            "provider": self.provider_name,
            "model_provider": f"{self.vendor}_proxy",
            f"{self.vendor}_base_url": self._base_url,
            f"{self.vendor}_reasoning_effort": self._effort,
            f"{self.vendor}_max_tokens": self._max_tokens,
            **({"deepseek_thinking_type": self._thinking} if self.vendor == "deepseek" else {}),
            "pricing_basis": self._route.pricing_basis,
        }

    def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        raw = super().run_inference(pipeline, request)
        raw.raw_output["model_provider"] = f"{self.vendor}_proxy"
        raw.raw_output[f"{self.vendor}_model_cost_usd"] = raw.raw_output["cost_usd"]
        return raw


@register_provider("codex_deepseek_extract")
class CodexDeepSeekExtractProvider(_TranslatedCodex):
    DEFAULT_MODEL = DEEPSEEK_FLASH_MODEL
    vendor = "deepseek"
    routes = DEEPSEEK_CODEX_ROUTES
    context_window = 272_000


@register_provider("codex_glm_extract")
class CodexGLMExtractProvider(_TranslatedCodex):
    DEFAULT_MODEL = GLM_MODEL
    vendor = "glm"
    routes = GLM_CODEX_ROUTES
    context_window = 1_040_000
