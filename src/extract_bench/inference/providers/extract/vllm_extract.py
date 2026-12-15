"""vLLM vision-model one-shot extraction provider.

Talks to an OpenAI-compatible vLLM server that hosts a vision-language model
(e.g. the Qwen3.6-35B-A3B-FP8 self-hosted deployment). The document is rasterized to
one image per page and sent directly to the model — no upstream parse stage —
mirroring the ``*_oneshot_structured_output_file`` cloud-API pipelines but for a
self-hosted vLLM endpoint.

Structured output uses the OpenAI ``response_format``: json_schema guided
decoding when ``structured_output`` is true, json_object mode otherwise (what
the registered pipelines use). The extract schema is also inlined into the
prompt so the model sees the field names/descriptions.
"""

from __future__ import annotations

import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from openai import OpenAI

from extract_bench.inference.cost_accounting import preserve_cost_on_error, record_response_cost
from extract_bench.inference.cost_contract import COST_PER_PAGE_USD, COST_USD, EXTRACT_COST_USD, USAGE
from extract_bench.inference.limits import EXTRACT_HARD_TIMEOUT_S, execution_budget
from extract_bench.inference.providers.base import (
    Provider,
    ProviderConfigError,
    ProviderPermanentError,
    ProviderTransientError,
)
from extract_bench.inference.providers.extract.chat_stream import (
    STREAM_USAGE_OPTIONS,
    ChatStreamResult,
    read_chat_stream,
)
from extract_bench.inference.providers.extract.direct_model_utils import (
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_USER_INSTRUCTION,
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
from extract_bench.inference.providers.extract.response_json import parse_model_json
from extract_bench.inference.providers.registry import register_provider
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest, InferenceResult, RawInferenceResult
from extract_bench.schemas.product import ProductType

_THINK_RE = re.compile(r"^\s*<think>.*?(?:</think>\s*|\Z)", re.DOTALL)


@register_provider("vllm_extract")
class VLLMExtractProvider(Provider):
    """One-shot structured extraction through an OpenAI-compatible vLLM VLM.

    Configuration options:
        - server_url (str, required): vLLM server base URL (self-hosted deployment).
        - model (str, required): Served model name (e.g. "qwen3.6-35b-a3b-fp8").
        - api_key_env (str, default "VLLM_API_KEY"): env var for the bearer key.
        - dpi (int, default 150): rasterization DPI for PDF pages.
        - max_pages (int | None, default None): cap on pages sent (None = all).
        - max_tokens (int, optional): output-token ceiling. Omit to use the server budget.
        - temperature (float, default 0.0): sampling temperature.
        - structured_output (bool, default True): use response_format json_schema
          guided decoding; when False fall back to json_object mode.
        - additional_properties_false (bool, default True): close every object.
        - schema_name (str, default "extraction"): json_schema name field.
        - strict (bool, default False): json_schema strict flag.
        - timeout_s (float, default 10800): request timeout.
        - input_price_per_1m / output_price_per_1m (float, default 0.0):
          self-hosted, so cost defaults to 0; override to attribute compute.
        - max_cost_usd (float | None): optional per-doc budget flag.
    """

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None):
        super().__init__(provider_name, base_config)

        # There is no default endpoint: the deployment is yours. A pipeline can
        # name the env var that carries its URL (`endpoint_env_var`) so several
        # self-hosted models can share this provider without hardcoding hosts.
        server_url = self.base_config.get("server_url")
        endpoint_env_var = self.base_config.get("endpoint_env_var")
        if not server_url and endpoint_env_var:
            server_url = os.environ.get(str(endpoint_env_var), "")
        if not server_url:
            raise ProviderConfigError(
                "vllm_extract requires 'server_url' in config"
                + (f" or the {endpoint_env_var} environment variable." if endpoint_env_var else ".")
            )
        self._server_url: str = str(server_url).rstrip("/")

        self._model: str = self.base_config.get("model", "")
        if not self._model:
            raise ProviderConfigError("vllm_extract requires 'model' in config.")

        api_key_env = self.base_config.get("api_key_env", "VLLM_API_KEY")
        # vLLM tolerates any bearer when --api-key is unset; use a dummy fallback.
        self._api_key: str = os.environ.get(api_key_env, "") or "dummy"

        self._dpi: int = int(self.base_config.get("dpi", 150))
        max_pages_cfg = self.base_config.get("max_pages")
        self._max_pages: int | None = int(max_pages_cfg) if max_pages_cfg is not None else None
        max_tokens = self.base_config.get("max_tokens")
        self._max_tokens: int | None = int(max_tokens) if max_tokens is not None else None
        self._temperature: float = float(self.base_config.get("temperature", 0.0))
        self._structured_output: bool = bool(self.base_config.get("structured_output", True))
        self._additional_properties_false: bool = bool(self.base_config.get("additional_properties_false", True))
        self._schema_name: str = self.base_config.get("schema_name", "extraction")
        self._strict: bool = bool(self.base_config.get("strict", False))
        self._system_prompt: str = self.base_config.get("system_prompt", DEFAULT_SYSTEM_PROMPT)
        self._user_instruction: str = self.base_config.get("user_instruction", DEFAULT_USER_INSTRUCTION)
        self._timeout_s: float = float(
            self.base_config.get("timeout_s", self.base_config.get("timeout", EXTRACT_HARD_TIMEOUT_S))
        )
        self._max_cost_usd: float | None = self.base_config.get("max_cost_usd")

        self._input_price_per_1m: float = float(self.base_config.get("input_price_per_1m", 0.0))
        self._output_price_per_1m: float = float(self.base_config.get("output_price_per_1m", 0.0))

        self._client = OpenAI(
            api_key=self._api_key,
            base_url=f"{self._server_url}/v1",
            timeout=self._timeout_s,
            # A timed-out generation continues on the remote vLLM server.
            # SDK-level retries create duplicate orphaned generations that
            # consume every GPU slot, so leave retry policy to the benchmark.
            max_retries=0,
        )

    # -- internals ----------------------------------------------------------

    def _prepare_schema(self, schema: dict[str, Any]) -> dict[str, Any]:
        if self._additional_properties_false:
            return add_additional_properties_false(schema)
        return schema

    def _build_user_content(
        self, page_images: list[str], schema: dict[str, Any], compact_schema: bool = False
    ) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}} for b64 in page_images
        ]
        schema_text = prompt_schema(schema, compact_schema)
        text = (
            "Extract every field from the attached document page image(s) according to the JSON schema below.\n\n"
            "JSON schema:\n"
            f"{schema_text}\n\n"
            "Return only one valid JSON object matching the schema. Do not wrap it in markdown fences.\n\n"
            f"{self._user_instruction}"
        )
        content.append({"type": "text", "text": text})
        return content

    def _response_format(self, schema: dict[str, Any]) -> dict[str, Any]:
        if not self._structured_output:
            return {"type": "json_object"}
        return {
            "type": "json_schema",
            "json_schema": {
                "name": self._schema_name,
                "schema": schema,
                "strict": self._strict,
            },
        }

    def _call_api(
        self,
        schema: dict[str, Any],
        page_images: list[str],
        max_tokens: int | None,
        compact_schema: bool,
    ) -> ChatStreamResult:
        # Build the request as a dict[str, Any] and splat it in: the OpenAI SDK's
        # typed create() overloads reject our list/dict message+response_format
        # shapes under strict mypy, and passing **kwargs sidesteps that (same
        # approach as deepseek_extract / glm_extract).
        kwargs: dict[str, Any] = {
            "model": self._model,
            "temperature": self._temperature,
            "stream_options": STREAM_USAGE_OPTIONS,
            "messages": [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": self._build_user_content(page_images, schema, compact_schema)},
            ],
            "response_format": self._response_format(schema),
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        budget = execution_budget()
        return read_chat_stream(self._client, budget, **kwargs, timeout=min(self._timeout_s, budget.remaining()))

    def _parse_response(self, response: ChatStreamResult, max_tokens: int | None) -> dict[str, Any]:
        original = response.content
        content = _THINK_RE.sub("", original, count=1)
        usage = self._extract_usage(response)
        cost_usd = None
        if "input_tokens" in usage or "output_tokens" in usage:
            cost_usd = (
                usage.get("input_tokens", 0) / 1_000_000 * self._input_price_per_1m
                + usage.get("output_tokens", 0) / 1_000_000 * self._output_price_per_1m
            )
        accounting = record_response_cost(
            cost_usd,
            usage,
            complete="input_tokens" in usage and "output_tokens" in usage,
            component_id=f"{self.provider_name}/{response.id}" if response.id is not None else None,
        )
        with preserve_cost_on_error({**accounting, USAGE: usage}):
            parsed = parse_model_json(
                content, response.finish_reason, original=original, usage=usage, stream_evidence=response.evidence()
            )
        return {
            **accounting,
            **parsed,
            "model": self._model,
            USAGE: usage,
            "_config": {
                "provider": "vllm_extract",
                "server_url": self._server_url,
                "dpi": self._dpi,
                "max_pages": self._max_pages,
                "max_tokens": max_tokens,
                "temperature": self._temperature,
                "structured_output": self._structured_output,
                "additional_properties_false": self._additional_properties_false,
                "strict": self._strict,
                "max_cost_usd": self._max_cost_usd,
                "input_price_per_1m": self._input_price_per_1m,
                "output_price_per_1m": self._output_price_per_1m,
            },
        }

    @staticmethod
    def _extract_usage(response: Any) -> dict[str, int]:
        usage = getattr(response, "usage", None)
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
        counters = {"input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": total_tokens}
        return {key: value for key, value in counters.items() if value is not None}

    _CTX_LIMIT_RE = re.compile(r"maximum (?:context|model) length is (\d+)", re.IGNORECASE)
    _CTX_INPUT_RE = re.compile(
        r"(?:has|contains|have)\s+(?P<lower_bound>at least )?(?P<count>\d+)\s+(?:input|prompt) tokens", re.IGNORECASE
    )

    @classmethod
    def _remaining_context(cls, message: str) -> tuple[int, bool] | None:
        """Return remaining tokens and whether the input count was exact."""
        limit = cls._CTX_LIMIT_RE.search(message)
        inp = cls._CTX_INPUT_RE.search(message)
        if not limit or not inp:
            return None
        return int(limit.group(1)) - int(inp["count"]), inp["lower_bound"] is None

    def _call_api_fitting_context(self, schema: dict[str, Any], page_images: list[str]) -> dict[str, Any]:
        return fit_input(schema, page_images, self._fit_output, inline_schema=True)

    def _fit_output(self, schema: dict[str, Any], pages: list[str], compact: bool) -> dict[str, Any]:
        cap = self._max_tokens
        try:
            response = self._call_api(schema, pages, cap, compact)
        except Exception as exc:
            remaining = self._remaining_context(str(exc))
            if cap is None or remaining is None or not 0 < remaining[0] < cap or not is_size_error(exc):
                raise
            # Only the server knows the exact remainder for a lower-bound prompt count.
            tokens, exact = remaining
            cap = tokens if exact else None
            response = self._call_api(schema, pages, cap, compact)

        result = self._parse_response(response, cap)
        if cap is not None and cap != self._max_tokens:
            result["max_tokens_fitted"] = cap
        return result

    # -- Provider interface -------------------------------------------------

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

        started_at = datetime.now()
        file_path = Path(request.source_file_path)
        if not file_path.exists():
            raise ProviderPermanentError(f"File not found: {file_path}")

        schema = self._prepare_schema(request.schema_override)

        try:
            page_images = render_pages(file_path, self._dpi, self._max_pages)
            raw_output = self._call_api_fitting_context(schema, page_images)
        except (ProviderPermanentError, ProviderTransientError, ProviderConfigError):
            raise
        except Exception as e:
            if is_transient(e):
                raise ProviderTransientError(f"Transient error during vLLM extraction: {e}") from e
            raise ProviderPermanentError(f"Error during vLLM extraction: {e}") from e

        completed_at = datetime.now()
        latency_ms = int((completed_at - started_at).total_seconds() * 1000)

        cost_usd = raw_output[COST_USD]
        num_pages = page_count(file_path)
        raw_output[EXTRACT_COST_USD] = cost_usd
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
