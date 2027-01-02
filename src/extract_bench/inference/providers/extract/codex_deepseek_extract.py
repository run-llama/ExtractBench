"""Codex extraction via the shared Responses-to-Chat protocol adapter."""

from __future__ import annotations

import os
from typing import Any

from extract_bench.inference.agents.runtime import Proxy, stream_proxy
from extract_bench.inference.providers.base import ProviderConfigError
from extract_bench.inference.providers.extract.codex_code_extract import CodexCodeExtractProvider
from extract_bench.inference.providers.registry import register_provider
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest, RawInferenceResult
from extract_bench.utils.model_prices import (
    DEEPINFRA_GLM_FLASH_MODEL,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_FLASH_MODEL,
    DEEPSEEK_LEGACY_FLASH,
    FIREWORKS_BASE_URL,
    FIREWORKS_DEEPSEEK_V4_PRO_MODEL,
    GLM_MODEL,
)


class _TranslatedCodex(CodexCodeExtractProvider):
    DEFAULT_MAX_TOKENS = None
    vendor: str
    pricing_basis: str

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None) -> None:
        cfg = dict(base_config or {})
        model = cfg.get("model", self.DEFAULT_MODEL)
        deepinfra = self.vendor == "glm" and model == DEEPINFRA_GLM_FLASH_MODEL
        key_name = "deepinfra_api_key" if deepinfra else f"{self.vendor}_api_key"
        key = cfg.pop(key_name, None) or cfg.get("api_key") or os.getenv(key_name.upper())
        if not key:
            raise ProviderConfigError(f"{key_name.upper()} is required for {provider_name}")
        if deepinfra:
            base_url = "https://api.deepinfra.com/v1/openai"
            self.pricing_basis = "glm_5_3_flash_deepinfra_via_codex_model_provider"
        elif self.vendor == "glm" or model.startswith("accounts/fireworks/models/"):
            base_url = FIREWORKS_BASE_URL
        else:
            base_url = DEEPSEEK_BASE_URL
        if model.startswith("accounts/fireworks/models/") and self.vendor == "deepseek":
            self.pricing_basis = "deepseek_fireworks_via_codex_model_provider"
        self._base_url = cfg.get("base_url", base_url).rstrip("/")
        self._thinking = cfg.get("thinking_type")
        self._max_tokens = cfg.get("max_tokens")
        self._effort = cfg.get("reasoning_effort")
        cfg.pop("api_key", None)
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
        glm = self.vendor == "glm"
        if self._model == DEEPINFRA_GLM_FLASH_MODEL:
            title, comp_hash = "GLM 5.3 Flash", "glm-5-3-flash-proxy"
        elif glm:
            title, comp_hash = "GLM 5.2", "glm-5-2-proxy"
        else:
            title = "DeepSeek V4 Pro Fireworks" if self._model == FIREWORKS_DEEPSEEK_V4_PRO_MODEL else "DeepSeek"
            comp_hash = "deepseek-proxy"
        return stream_proxy(
            self._base_url + "/chat/completions",
            self._upstream_key,
            self._model,
            self._plan,
            translation={
                "parameters": params,
                "model": self._model,
                "response_model": DEEPSEEK_FLASH_MODEL if self._model == DEEPSEEK_LEGACY_FLASH else self._model,
                "context_window": 1_040_000 if glm else 272000,
                "comp_hash": comp_hash,
                "display_name": f"{title} Proxy",
                "description": f"{title} via the Codex Responses proxy.",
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
            "pricing_basis": self.pricing_basis,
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
    pricing_basis = "deepseek_api_peak_via_codex_model_provider"


@register_provider("codex_glm_extract")
class CodexGLMExtractProvider(_TranslatedCodex):
    DEFAULT_MODEL = GLM_MODEL
    vendor = "glm"
    pricing_basis = "glm_5_2_serverless_via_codex_model_provider"
