"""One streamed Chat Completions extraction with provider-specific document handling."""

from __future__ import annotations

import base64
import os
import re
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from openai import BadRequestError, OpenAI

from extract_bench.inference.cost_accounting import preserve_cost_on_error, record_response_cost
from extract_bench.inference.cost_contract import (
    COST_PER_PAGE_USD,
    COST_USD,
    EXTRACT_COST_USD,
    PARSE_COST_USD,
    USAGE,
)
from extract_bench.inference.limits import EXTRACT_HARD_TIMEOUT_S, ExecutionBudget, execution_budget
from extract_bench.inference.providers.base import (
    Provider,
    ProviderConfigError,
    ProviderError,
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
from extract_bench.inference.providers.extract.input_fitting import (
    fit_input,
    is_size_error,
    is_transient,
    prompt_schema,
    render_pages,
)
from extract_bench.inference.providers.extract.parsed_text_source import create_parse_text_source
from extract_bench.inference.providers.extract.response_json import parse_model_json
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest, InferenceResult, RawInferenceResult
from extract_bench.schemas.product import ProductType

# DeepSeek reports exact counts for an overcommitted Chat Completions request.
_CONTEXT_OVERFLOW = re.compile(
    r"maximum context length is (\d+) tokens\. However, you requested \d+ tokens "
    r"\((\d+) in the messages, \d+ in the completion\)",
)


type Source = Path | list[str] | str | dict[str, str]
type Rates = tuple[float, float, float]


class ChatExtractProvider(Provider):
    """The source is a file, rendered pages, parsed text or an uploaded file reference.

    Each deployment specifies its input representation up front. Fitting can reduce
    the configured input on rejection, but cannot switch to a different pipeline.
    """

    DEFAULT_MODEL: str
    DEFAULT_MAX_TOKENS: int | None = None
    TOKEN_LIMIT_PARAM = "max_tokens"
    DEFAULT_TEMPERATURE: float | None = 0
    BASE_URL: str
    API_KEY_ENV: str
    RATES: Mapping[str, Rates]
    PRICING_BASIS: str
    LABEL: str
    PAGE_DPI: int | None = None
    _fit_document = True
    _pdf_max_bytes: int | None = None
    _allow_arithmetic_pdf = False

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None) -> None:
        super().__init__(provider_name, base_config)
        cfg = self.base_config
        self._model: str = cfg.get("model", self.DEFAULT_MODEL)
        self._base_url: str = cfg.get("base_url", self.BASE_URL)
        api_key = cfg.get("api_key") or os.getenv(self.API_KEY_ENV)
        if not api_key:
            raise ProviderConfigError(f"{self.API_KEY_ENV} is required for {provider_name}.")
        self._additional_properties_false = bool(cfg.get("additional_properties_false", True))
        self._system_prompt: str = cfg.get("system_prompt", DEFAULT_SYSTEM_PROMPT)
        self._user_instruction: str = cfg.get("user_instruction", DEFAULT_USER_INSTRUCTION)
        temperature = cfg.get("temperature", self.DEFAULT_TEMPERATURE)
        self._temperature = float(temperature) if temperature is not None else None
        self._reasoning_effort: str | None = cfg.get("reasoning_effort")
        self._max_cost_usd: float | None = cfg.get("max_cost_usd")
        self._api_timeout_s = float(cfg.get("api_timeout_s", cfg.get("timeout_s", EXTRACT_HARD_TIMEOUT_S)))
        cap = cfg.get("max_tokens", self.DEFAULT_MAX_TOKENS)
        self._max_tokens = int(cap) if cap is not None else None
        self._dpi = int(cfg.get("dpi", self.PAGE_DPI)) if self.PAGE_DPI is not None else None
        self._max_pages = int(cfg["max_pages"]) if cfg.get("max_pages") is not None else None
        rates = self.RATES.get(self._model)
        if rates is None:
            if "input_price_per_1m" not in cfg or "output_price_per_1m" not in cfg:
                raise ProviderConfigError(f"No {provider_name} pricing for model {self._model!r}")
            rates = (cfg["input_price_per_1m"], cfg["input_price_per_1m"], cfg["output_price_per_1m"])
        self._input_price_per_1m = float(cfg.get("input_price_per_1m", rates[0]))
        self._cached_input_price_per_1m = float(cfg.get("cached_input_price_per_1m", rates[1]))
        self._output_price_per_1m = float(cfg.get("output_price_per_1m", rates[2]))
        self._client = OpenAI(api_key=api_key, base_url=self._base_url, timeout=self._api_timeout_s, max_retries=0)

    def _prepare_schema(self, schema: dict[str, Any]) -> dict[str, Any]:
        if self._additional_properties_false:
            return add_additional_properties_false(schema)
        return schema

    def _build_file_block(self, source_path: Path) -> dict[str, Any]:
        ext = source_path.suffix.lower()
        if ext not in IMAGE_EXTENSIONS:
            raise ProviderPermanentError(f"Unsupported image type: {ext}")
        mime = "image/jpeg" if ext == ".jpg" else f"image/{ext[1:]}"
        data = base64.b64encode(source_path.read_bytes()).decode("ascii")
        return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}

    def _build_file_blocks(self, source: Path | list[str] | dict[str, str]) -> list[dict[str, Any]]:
        if isinstance(source, Path):
            return [self._build_file_block(source)]
        if isinstance(source, dict):
            return [source]
        return [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{page}"}} for page in source]

    def _extra_request_kwargs(self) -> dict[str, Any]:
        return {"stream_options": STREAM_USAGE_OPTIONS}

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

    def _user_content(self, schema: dict[str, Any], source: Source, compact: bool) -> str | list[dict[str, Any]]:
        if isinstance(source, str):
            return (
                "Extract every field from the parsed document text according to the JSON schema.\n\n"
                f"Document text:\n{source}\n\nJSON schema:\n{prompt_schema(schema, compact)}\n\n"
                "Return only one valid JSON object. Do not wrap it in markdown fences.\n\n"
                f"{self._user_instruction}"
            )
        return [*self._build_file_blocks(source), {"type": "text", "text": self._build_prompt(schema, compact)}]

    def _context_headroom(
        self, error: Exception, messages: list[dict[str, Any]], budget: ExecutionBudget
    ) -> tuple[int, bool] | None:
        """Return the available output tokens and whether the input count was exact."""
        if not isinstance(error, BadRequestError):
            return None
        counts = _CONTEXT_OVERFLOW.search(error.message)
        return (int(counts[1]) - int(counts[2]), True) if counts is not None else None

    def _call_api(self, schema: dict[str, Any], source: Source, compact: bool = False) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": self._user_content(schema, source, compact)},
            ],
            "response_format": self._response_format(schema),
            **self._extra_request_kwargs(),
        }
        if self._temperature is not None:
            kwargs["temperature"] = self._temperature
        if self._reasoning_effort:
            kwargs["reasoning_effort"] = self._reasoning_effort
        limit_param = self.TOKEN_LIMIT_PARAM
        if self._max_tokens is not None:
            kwargs[limit_param] = self._max_tokens
        budget = execution_budget()
        kwargs["timeout"] = min(self._api_timeout_s, budget.remaining())
        try:
            response = read_chat_stream(self._client, budget, **kwargs)
        except Exception as exc:
            if self._max_tokens is None or not is_size_error(exc):
                raise
            remaining = self._context_headroom(exc, kwargs["messages"], budget)
            if remaining is None or not 0 < remaining[0] < self._max_tokens:
                raise
            # For a lower-bound prompt count, only the server knows the exact remainder.
            tokens, exact = remaining
            if exact:
                kwargs[limit_param] = tokens
            else:
                del kwargs[limit_param]
            kwargs["timeout"] = min(self._api_timeout_s, budget.remaining())
            response = read_chat_stream(self._client, budget, **kwargs)
        usage = self._extract_usage(response)
        cost = self._estimate_cost_usd(usage) if "input_tokens" in usage or "output_tokens" in usage else None
        accounting = record_response_cost(
            cost,
            usage,
            complete="input_tokens" in usage and "output_tokens" in usage,
            component_id=f"{self.provider_name}/{response.id}" if response.id is not None else None,
        )
        with preserve_cost_on_error({**accounting, USAGE: usage}):
            parsed = parse_model_json(
                self._answer(response.content),
                response.finish_reason,
                original=response.content,
                usage=usage,
                stream_evidence=response.evidence(),
            )
        return {
            **(
                {"max_tokens_fitted": kwargs[limit_param]}
                if limit_param in kwargs and kwargs[limit_param] != self._max_tokens
                else {}
            ),
            **accounting,
            **parsed,
            "model": self._model,
            USAGE: usage,
            "_config": self._settings(kwargs.get(limit_param)),
        }

    def _answer(self, content: str) -> str:
        return content

    def _settings(self, cap: int | None) -> dict[str, Any]:
        settings = {
            "provider": self.LABEL,
            "base_url": self._base_url,
            "input_mode": "file" if self._dpi is None else "page_images",
            "additional_properties_false": self._additional_properties_false,
            "temperature": self._temperature,
            "reasoning_effort": self._reasoning_effort,
            "max_tokens": cap,
            "api_timeout_s": self._api_timeout_s,
            "max_cost_usd": self._max_cost_usd,
            "pricing_basis": self.PRICING_BASIS,
            "input_price_per_1m": self._input_price_per_1m,
            "cached_input_price_per_1m": self._cached_input_price_per_1m,
            "output_price_per_1m": self._output_price_per_1m,
        }
        if self._dpi is not None:
            settings.update(dpi=self._dpi, max_pages=self._max_pages)
        return settings

    def _extract_usage(self, response: Any) -> dict[str, int]:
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
        cached_input_tokens = self._cached_tokens(usage)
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

    def _cached_tokens(self, usage: Any) -> int:
        return int(getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", None) or 0)

    def _extract(self, request: InferenceRequest, path: Path, schema: dict[str, Any]) -> dict[str, Any]:
        if self._dpi is not None and path.suffix.lower() == ".pdf":
            pages = render_pages(path, self._dpi, self._max_pages)
            return self._call_api_fitting_context(schema, pages)
        return fit_input(
            schema,
            path,
            self._call_api,
            inline_schema=True,
            pdf_max_bytes=self._pdf_max_bytes,
            retry_pdf_compression=self._pdf_max_bytes is not None,
            allow_arithmetic_pdf=self._allow_arithmetic_pdf,
            fit_rejected_input=self._fit_document,
        )

    def _call_api_fitting_context(self, schema: dict[str, Any], pages: list[str]) -> dict[str, Any]:
        return fit_input(schema, pages, self._call_api, inline_schema=True)

    def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        if request.product_type != ProductType.EXTRACT:
            raise ProviderPermanentError(f"{self.provider_name} requires EXTRACT")
        schema = self.base_config.get("schema_override") or request.schema_override
        if not schema:
            raise ProviderPermanentError("schema_override is required for EXTRACT product type.")
        started_at = datetime.now()
        path = Path(request.source_file_path)
        if not path.exists():
            raise ProviderPermanentError(f"File not found: {path}")
        try:
            with execution_budget().activate():
                raw_output = self._extract(request, path, self._prepare_schema(schema))
        except ProviderError:
            raise
        except Exception as exc:
            raise _extraction_error(self.provider_name, exc) from exc
        completed_at = datetime.now()
        cost_usd = raw_output[COST_USD]
        num_pages = raw_output["num_pages"] if "num_pages" in raw_output else page_count(path)
        raw_output.setdefault(EXTRACT_COST_USD, cost_usd)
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
            latency_in_ms=int((completed_at - started_at).total_seconds() * 1000),
        )

    def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:
        return normalize_extract_result(raw_result)


def _extraction_error(name: str, exc: Exception) -> ProviderError:
    error = ProviderTransientError if is_transient(exc) else ProviderPermanentError
    return error(f"Error during {name} extraction: {exc}")


class FireworksUsage:
    """Fireworks reports cached tokens in either native or OpenAI usage fields."""

    def _cached_tokens(self, usage: Any) -> int:
        cached_input_tokens = getattr(usage, "prompt_cache_hit_tokens", None) or 0
        for details_name in ("prompt_tokens_details", "input_tokens_details"):
            details = getattr(usage, details_name, None)
            if details is None:
                continue
            cached_input_tokens = (
                getattr(details, "cached_tokens", None)
                or getattr(details, "cached_input_tokens", None)
                or cached_input_tokens
            )
        return int(cached_input_tokens)


class ParsedChatProvider(FireworksUsage, ChatExtractProvider):
    """Explicit two-stage pipelines reuse a single parse across size rejections."""

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None) -> None:
        super().__init__(provider_name, base_config)
        if self.base_config.get("input_mode", "parsed_text") != "parsed_text":
            raise ProviderConfigError(f"{provider_name} requires parsed_text")
        self._parse_text_source = create_parse_text_source(self.base_config.get("parse_source"))

    def _settings(self, cap: int | None) -> dict[str, Any]:
        return {
            **super()._settings(cap),
            "input_mode": "parsed_text",
            "parse_source": self.base_config.get("parse_source") or {},
        }

    def _extract(self, request: InferenceRequest, path: Path, schema: dict[str, Any]) -> dict[str, Any]:
        doc = self._parse_text_source.parse(request)
        try:
            raw = fit_input(schema, doc.text, self._call_api, inline_schema=True)
        except ProviderError as error:
            doc.add_error_cost(error)
            raise
        except Exception as exc:
            failure = _extraction_error(self.provider_name, exc)
            doc.add_error_cost(failure)
            raise failure from exc
        raw[EXTRACT_COST_USD] = raw[COST_USD]
        raw[PARSE_COST_USD] = doc.parse_cost_usd
        raw[COST_USD] = doc.add_extract_cost(raw)
        raw.update(num_pages=doc.num_pages, parse_metadata=doc.metadata, parsed_text=doc.text)
        return raw


class PageImageChatProvider(ChatExtractProvider):
    """The vLLM and Fireworks Kimi registrations use the same page-specific prompt."""

    PAGE_DPI = 150

    def _build_prompt(self, schema: dict[str, Any], compact: bool) -> str:
        return (
            "Extract every field from the attached document page image(s) according to the JSON schema below.\n\n"
            f"JSON schema:\n{prompt_schema(schema, compact)}\n\n"
            "Return only one valid JSON object matching the schema. Do not wrap it in markdown fences.\n\n"
            f"{self._user_instruction}"
        )
