"""GLM (z.ai) direct-file structured extraction provider.

GLM-5.3-flash extraction over the raw document, through z.ai's
OpenAI-compatible chat completions endpoint. The source file is sent inline —
PDFs (and other document types z.ai accepts: txt, docx, xlsx, pptx) as a
``file_url`` block, raw images as an ``image_url`` block — both base64 data URLs;
z.ai has no Files API, so nothing is uploaded first. Structured output is
requested via ``response_format={"type": "json_object"}`` with the target JSON
schema embedded in the prompt (the same approach as the parsed-text
``glm_extract`` provider, which is proven against GLM chat completions).

Thinking is always on for GLM-5.3-flash; ``reasoning_tokens`` are part of
``completion_tokens`` and billed at the output rate.
"""

from __future__ import annotations

import base64
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from openai import BadRequestError, OpenAI

from extract_bench.inference.cost_accounting import preserve_cost_on_error, record_response_cost
from extract_bench.inference.cost_contract import (
    COST_PER_PAGE_USD,
    COST_USD,
    EXTRACT_COST_USD,
    USAGE,
)
from extract_bench.inference.limits import EXTRACT_HARD_TIMEOUT_S, ExecutionBudget, execution_budget
from extract_bench.inference.providers.base import (
    Provider,
    ProviderConfigError,
    ProviderPermanentError,
    ProviderTransientError,
)
from extract_bench.inference.providers.extract.chat_stream import STREAM_USAGE_OPTIONS, read_chat_stream
from extract_bench.inference.providers.extract.direct_model_utils import (
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_USER_INSTRUCTION,
    IMAGE_EXTENSIONS,
    add_additional_properties_false,
    normalize_extract_result,
    page_count,
)
from extract_bench.inference.providers.extract.input_fitting import fit_input, is_transient, prompt_schema, render_pages
from extract_bench.inference.providers.extract.response_json import parse_model_json
from extract_bench.inference.providers.registry import register_provider
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest, InferenceResult, RawInferenceResult
from extract_bench.schemas.product import ProductType

# z.ai list pricing: USD per million tokens (input, cached_input, output).
# A 50%-off promo (0.075 / 0.015 / 0.25) runs through 2026-09-09; list price is
# used so the benchmark cost stays stable after it ends.
# Source: https://docs.z.ai/guides/overview/pricing (verified 2026-08-26)
_GLM_ZAI_EXTRACT_PRICING_PER_M: dict[str, tuple[float, float, float]] = {
    "glm-5.3-flash": (0.15, 0.03, 0.50),
}

# DeepSeek reports exact counts for an overcommitted Chat Completions request.
_CONTEXT_OVERFLOW = re.compile(
    r"maximum context length is (\d+) tokens\. However, you requested \d+ tokens "
    r"\((\d+) in the messages, \d+ in the completion\)",
)


_ZAI_BASE_URL = "https://api.z.ai/api/paas/v4"

_DEEPINFRA_BASE_URL = "https://api.deepinfra.com/v1/openai"
_DEEPINFRA_GLM_5_3_FLASH_MODEL = "zai-org/GLM-5.3-Flash"

# DeepInfra serverless pricing: USD per million tokens (input, cached input,
# output). Source: https://deepinfra.com/dash/models/details?model=zai-org%2FGLM-5.3-Flash
# (verified 2026-08-28).
_GLM_DEEPINFRA_EXTRACT_PRICING_PER_M: dict[str, tuple[float, float, float]] = {
    _DEEPINFRA_GLM_5_3_FLASH_MODEL: (0.15, 0.03, 0.50),
}


@register_provider("glm_zai_extract")
class GLMZaiExtractProvider(Provider):
    """Structured extraction over the raw document via GLM-5.3-flash on z.ai."""

    DEFAULT_MODEL = "glm-5.3-flash"
    # z.ai accepts up to 131072 tokens for GLM-5.3-Flash, including reasoning.
    DEFAULT_MAX_TOKENS: int | None = 131072
    DEFAULT_TEMPERATURE: float | None = 0
    _provider_label = "glm_zai"
    _fit_document = True
    _pdf_max_bytes: int | None = None
    _allow_arithmetic_pdf = False
    _dpi: int | None = None
    _max_pages: int | None = None

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None):
        super().__init__(provider_name, base_config)

        self._api_key = self.base_config.get("api_key") or os.getenv("GLM_ZAI_API_KEY")
        if not self._api_key:
            raise ProviderConfigError(
                "GLM z.ai API key is required. Set GLM_ZAI_API_KEY or pass api_key in base_config."
            )

        self._model: str = self.base_config.get("model", self.DEFAULT_MODEL)
        self._base_url: str = self.base_config.get("base_url", _ZAI_BASE_URL)
        self._additional_properties_false: bool = bool(self.base_config.get("additional_properties_false", True))
        self._system_prompt: str = self.base_config.get("system_prompt", DEFAULT_SYSTEM_PROMPT)
        self._user_instruction: str = self.base_config.get("user_instruction", DEFAULT_USER_INSTRUCTION)
        temperature = self.base_config.get("temperature", self.DEFAULT_TEMPERATURE)
        self._temperature = float(temperature) if temperature is not None else None
        self._reasoning_effort: str | None = self.base_config.get("reasoning_effort")
        self._max_cost_usd: float | None = self.base_config.get("max_cost_usd")
        self._api_timeout_s: float = float(
            self.base_config.get("api_timeout_s", self.base_config.get("timeout_s", EXTRACT_HARD_TIMEOUT_S))
        )
        max_tokens_cfg = self.base_config.get("max_tokens", self.DEFAULT_MAX_TOKENS)
        self._max_tokens: int | None = int(max_tokens_cfg) if max_tokens_cfg is not None else None

        # Optional pipeline-level schema override kept inline so provider
        # configurations remain portable.
        config_schema = self.base_config.get("schema_override")
        self._schema_override_from_config: dict[str, Any] | None = (
            config_schema if isinstance(config_schema, dict) else None
        )

        default_input, default_cached_input, default_output = self._pricing_for_model(self._model)
        self._input_price_per_1m: float = float(self.base_config.get("input_price_per_1m", default_input))
        self._cached_input_price_per_1m: float = float(
            self.base_config.get("cached_input_price_per_1m", default_cached_input)
        )
        self._output_price_per_1m: float = float(self.base_config.get("output_price_per_1m", default_output))

        self._client = OpenAI(
            api_key=self._api_key,
            base_url=self._base_url,
            timeout=self._api_timeout_s,
            max_retries=0,
        )

    @staticmethod
    def _pricing_for_model(model: str) -> tuple[float, float, float]:
        matches = [
            (prefix, rates) for prefix, rates in _GLM_ZAI_EXTRACT_PRICING_PER_M.items() if model.startswith(prefix)
        ]
        return max(matches, key=lambda item: len(item[0]))[1] if matches else (0.0, 0.0, 0.0)

    def _prepare_schema(self, schema: dict[str, Any]) -> dict[str, Any]:
        if self._additional_properties_false:
            return add_additional_properties_false(schema)
        return schema

    def _build_file_block(self, source_path: Path) -> dict[str, Any]:
        ext = source_path.suffix.lower()
        with open(source_path, "rb") as f:
            b64 = base64.standard_b64encode(f.read()).decode("utf-8")
        if ext in IMAGE_EXTENSIONS:
            mime = IMAGE_EXTENSIONS[ext]
            return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
        # PDFs and other document types z.ai accepts (txt, docx, xlsx, pptx)
        # ride in a file_url block.
        return {"type": "file_url", "file_url": {"url": f"data:application/pdf;base64,{b64}"}}

    def _build_file_blocks(self, source: Path | list[str]) -> list[dict[str, Any]]:
        if isinstance(source, Path):
            return [self._build_file_block(source)]
        return [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{page}"}} for page in source]

    def _extra_request_kwargs(self) -> dict[str, Any]:
        """Vendor-specific request kwargs merged into the chat-completions call.

        z.ai sends usage in its stream without an explicit request option.
        """
        return {}

    def _build_prompt(self, schema: dict[str, Any], compact: bool) -> str:
        return (
            "Extract every field from the attached document according to the JSON schema.\n\n"
            "JSON schema:\n"
            f"{prompt_schema(schema, compact)}\n\n"
            "Return only one valid JSON object. Do not wrap it in markdown fences.\n\n"
            f"{self._user_instruction}"
        )

    def _response_format(self, schema: dict[str, Any]) -> dict[str, Any]:
        return {"type": "json_object"}

    def _context_headroom(
        self,
        error: BadRequestError,
        messages: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> int | None:
        counts = _CONTEXT_OVERFLOW.search(error.message)
        return int(counts[1]) - int(counts[2]) if counts is not None else None

    def _call_api(self, schema: dict[str, Any], source_path: Path | list[str], compact: bool = False) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": self._system_prompt},
                {
                    "role": "user",
                    "content": [
                        *self._build_file_blocks(source_path),
                        {"type": "text", "text": self._build_prompt(schema, compact)},
                    ],
                },
            ],
            "response_format": self._response_format(schema),
        }
        if self._temperature is not None:
            kwargs["temperature"] = self._temperature
        if self._max_tokens is not None:
            kwargs["max_tokens"] = self._max_tokens
        if self._reasoning_effort:
            kwargs["reasoning_effort"] = self._reasoning_effort
        kwargs.update(self._extra_request_kwargs())

        budget = execution_budget()
        kwargs["timeout"] = min(self._api_timeout_s, budget.remaining())
        try:
            response = read_chat_stream(self._client, budget, **kwargs)
        except BadRequestError as exc:
            if self._max_tokens is None:
                raise
            remaining = self._context_headroom(exc, kwargs["messages"], budget)
            if remaining is None or not 0 < remaining < self._max_tokens:
                raise
            kwargs["max_tokens"] = remaining
            kwargs["timeout"] = min(self._api_timeout_s, budget.remaining())
            response = read_chat_stream(self._client, budget, **kwargs)
        usage = self._extract_usage(response)
        cost_usd = self._estimate_cost_usd(usage) if "input_tokens" in usage or "output_tokens" in usage else None
        response_id = getattr(response, "id", None)
        accounting = record_response_cost(
            cost_usd,
            usage,
            complete="input_tokens" in usage and "output_tokens" in usage,
            component_id=f"{self.provider_name}/{response_id}" if response_id is not None else None,
        )
        with preserve_cost_on_error({**accounting, USAGE: usage}):
            return {
                **accounting,
                **parse_model_json(
                    response.content, response.finish_reason, usage=usage, stream_evidence=response.evidence()
                ),
                "model": self._model,
                USAGE: usage,
                "_config": {
                    "provider": self._provider_label,
                    "base_url": self._base_url,
                    "input_mode": "page_images" if isinstance(source_path, list) else "file",
                    "additional_properties_false": self._additional_properties_false,
                    "temperature": self._temperature,
                    "reasoning_effort": self._reasoning_effort,
                    "max_tokens": kwargs.get("max_tokens"),
                    "api_timeout_s": self._api_timeout_s,
                    "max_cost_usd": self._max_cost_usd,
                    **self._pricing_snapshot(),
                },
            }

    @staticmethod
    def _extract_usage(response: Any) -> dict[str, int]:
        usage = getattr(response, USAGE, None)
        if usage is None:
            return {}

        input_tokens = getattr(usage, "prompt_tokens", None)
        if input_tokens is None:
            input_tokens = getattr(usage, "input_tokens", None)
        output_tokens = getattr(usage, "completion_tokens", None)
        if output_tokens is None:
            output_tokens = getattr(usage, "output_tokens", None)
        total_tokens = getattr(usage, "total_tokens", None)
        if total_tokens is None and input_tokens is not None and output_tokens is not None:
            total_tokens = input_tokens + output_tokens
        cached_input_tokens = 0
        details = getattr(usage, "prompt_tokens_details", None)
        if details is not None:
            cached_input_tokens = getattr(details, "cached_tokens", None) or 0

        counters = {
            "input_tokens": input_tokens,
            "cached_input_tokens": int(cached_input_tokens),
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
        }
        return {key: value for key, value in counters.items() if value is not None}

    def _estimate_cost_usd(self, usage: dict[str, int]) -> float:
        input_tokens = int(usage.get("input_tokens", 0) or 0)
        cached_input_tokens = int(usage.get("cached_input_tokens", 0) or 0)
        output_tokens = int(usage.get("output_tokens", 0) or 0)
        uncached_input_tokens = max(0, input_tokens - cached_input_tokens)
        return (
            uncached_input_tokens / 1_000_000 * self._input_price_per_1m
            + cached_input_tokens / 1_000_000 * self._cached_input_price_per_1m
            + output_tokens / 1_000_000 * self._output_price_per_1m
        )

    def _pricing_snapshot(self) -> dict[str, Any]:
        return {
            "pricing_basis": "glm_5_3_flash_zai_list",
            "input_price_per_1m": self._input_price_per_1m,
            "cached_input_price_per_1m": self._cached_input_price_per_1m,
            "output_price_per_1m": self._output_price_per_1m,
        }

    def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        if request.product_type != ProductType.EXTRACT:
            raise ProviderPermanentError(
                f"{type(self).__name__} only supports EXTRACT product type, got {request.product_type}"
            )
        effective_schema = self._schema_override_from_config or request.schema_override
        if not effective_schema:
            raise ProviderPermanentError(
                "schema_override is required for EXTRACT product type. "
                "Provide a JSON schema in InferenceRequest.schema_override or via the schema_override pipeline config."
            )

        started_at = datetime.now()
        file_path = Path(request.source_file_path)
        if not file_path.exists():
            raise ProviderPermanentError(f"File not found: {file_path}")

        schema = self._prepare_schema(effective_schema)

        try:
            if self._dpi is not None and file_path.suffix.lower() == ".pdf":
                pages = render_pages(file_path, self._dpi, self._max_pages)
                raw_output = fit_input(schema, pages, self._call_api, inline_schema=True)
            else:
                raw_output = fit_input(
                    schema,
                    file_path,
                    self._call_api,
                    inline_schema=True,
                    pdf_max_bytes=self._pdf_max_bytes,
                    retry_pdf_compression=self._pdf_max_bytes is not None,
                    allow_arithmetic_pdf=self._allow_arithmetic_pdf,
                    fit_rejected_input=self._fit_document,
                )
        except (ProviderPermanentError, ProviderTransientError, ProviderConfigError):
            raise
        except Exception as e:
            if is_transient(e):
                raise ProviderTransientError(f"Transient error during {self.provider_name} extraction: {e}") from e
            raise ProviderPermanentError(f"Error during {self.provider_name} extraction: {e}") from e

        completed_at = datetime.now()
        latency_ms = int((completed_at - started_at).total_seconds() * 1000)

        num_pages = page_count(file_path)
        cost_usd = raw_output[COST_USD]
        raw_output[EXTRACT_COST_USD] = cost_usd
        raw_output[COST_USD] = cost_usd
        raw_output["cost_exceeded_budget"] = (
            self._max_cost_usd is not None and cost_usd is not None and cost_usd > self._max_cost_usd
        )
        raw_output["num_pages"] = num_pages
        raw_output[COST_PER_PAGE_USD] = cost_usd / num_pages if num_pages > 0 and cost_usd is not None else None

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


@register_provider("glm_deepinfra_extract")
class GLMDeepInfraExtractProvider(GLMZaiExtractProvider):
    """One-shot GLM-5.3-Flash extraction through DeepInfra Chat Completions.

    DeepInfra's documented multimodal Chat Completions shape accepts page
    images through ``image_url`` content blocks. PDFs are therefore rasterized
    once and all pages are sent in a single model request.
    """

    DEFAULT_MODEL = _DEEPINFRA_GLM_5_3_FLASH_MODEL
    # max_output_tokens from https://api.deepinfra.com/models/zai-org/GLM-5.3-Flash
    DEFAULT_MAX_TOKENS = 1_048_576

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None):
        cfg = dict(base_config or {})
        api_key = cfg.get("api_key") or os.getenv("DEEPINFRA_API_KEY")
        if not api_key:
            raise ProviderConfigError(
                "DeepInfra API key is required. Set DEEPINFRA_API_KEY or pass api_key in base_config."
            )
        cfg["api_key"] = api_key
        cfg.setdefault("model", self.DEFAULT_MODEL)
        cfg.setdefault("base_url", _DEEPINFRA_BASE_URL)
        super().__init__(provider_name, cfg)

        self._dpi = int(self.base_config.get("dpi", 150))
        max_pages_cfg = self.base_config.get("max_pages")
        self._max_pages: int | None = int(max_pages_cfg) if max_pages_cfg is not None else None

    def _extra_request_kwargs(self) -> dict[str, Any]:
        return {"stream_options": STREAM_USAGE_OPTIONS}

    def _context_headroom(
        self,
        error: BadRequestError,
        messages: list[dict[str, Any]],
        budget: ExecutionBudget,
    ) -> int | None:
        remaining = super()._context_headroom(error, messages, budget)
        if remaining is not None or self._base_url.rstrip("/") != _DEEPINFRA_BASE_URL:
            return remaining
        if not re.search(r"context (?:window|length)|maximum sequence length", error.message, re.IGNORECASE):
            return None
        # DeepInfra's /v1/tokenize accepts the original multimodal chat messages
        # and reports both count and max_model_len. Include the assistant header.
        counts = self._client.post(
            "https://api.deepinfra.com/v1/tokenize",
            cast_to=object,
            body={"model": self._model, "messages": messages, "add_generation_prompt": True},
            options={"timeout": min(self._api_timeout_s, budget.remaining())},
        )
        if not isinstance(counts, dict):
            raise ProviderPermanentError("Expected a token count object from DeepInfra")
        return int(counts["max_model_len"]) - int(counts["count"])

    @staticmethod
    def _pricing_for_model(model: str) -> tuple[float, float, float]:
        matches = [
            (prefix, rates)
            for prefix, rates in _GLM_DEEPINFRA_EXTRACT_PRICING_PER_M.items()
            if model.startswith(prefix)
        ]
        return max(matches, key=lambda item: len(item[0]))[1] if matches else (0.0, 0.0, 0.0)

    def _call_api(self, schema: dict[str, Any], source_path: Path | list[str], compact: bool = False) -> dict[str, Any]:
        result = super()._call_api(schema, source_path, compact)
        result["_config"].update(
            {
                "provider": "glm_deepinfra",
                "input_mode": "page_images",
                "dpi": self._dpi,
                "max_pages": self._max_pages,
            }
        )
        return result

    def _pricing_snapshot(self) -> dict[str, Any]:
        return {
            "pricing_basis": "glm_5_3_flash_deepinfra",
            "input_price_per_1m": self._input_price_per_1m,
            "cached_input_price_per_1m": self._cached_input_price_per_1m,
            "output_price_per_1m": self._output_price_per_1m,
        }
