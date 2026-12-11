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

import base64
import io
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from openai import OpenAI

from extract_bench.inference.limits import EXTRACT_HARD_TIMEOUT_S, execution_budget
from extract_bench.inference.providers.base import (
    Provider,
    ProviderConfigError,
    ProviderPermanentError,
    ProviderTransientError,
)
from extract_bench.inference.providers.extract.direct_model_utils import (
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_USER_INSTRUCTION,
    IMAGE_EXTENSIONS,
    add_additional_properties_false,
    normalize_extract_result,
    page_count,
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

    def _render_page_images(self, source_path: Path) -> list[str]:
        """Return a list of base64-encoded PNGs, one per (capped) page."""
        ext = source_path.suffix.lower()
        if ext in IMAGE_EXTENSIONS:
            return [base64.b64encode(source_path.read_bytes()).decode("utf-8")]
        if ext != ".pdf":
            raise ProviderPermanentError(
                f"vllm_extract supports PDFs and {set(IMAGE_EXTENSIONS)}, got {source_path.suffix}"
            )
        try:
            from pdf2image import convert_from_path
        except ImportError as e:
            raise ProviderPermanentError("pdf2image is required for vllm_extract.") from e

        try:
            images = convert_from_path(str(source_path), dpi=self._dpi)
        except Exception as e:
            raise ProviderPermanentError(f"Error converting PDF to images: {e}") from e
        if not images:
            raise ProviderPermanentError(f"No pages found in PDF: {source_path}")
        if self._max_pages is not None:
            images = images[: self._max_pages]

        out: list[str] = []
        for img in images:
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            out.append(base64.b64encode(buf.getvalue()).decode("utf-8"))
        return out

    def _build_user_content(
        self, page_images: list[str], schema: dict[str, Any], compact_schema: bool = False
    ) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}} for b64 in page_images
        ]
        # Compact separators only in the context-recovery path: identical schema,
        # ~30% fewer tokens. The default stays pretty-printed so the prompt
        # matches the other one-shot pipelines byte for byte.
        schema_text = json.dumps(schema, separators=(",", ":")) if compact_schema else json.dumps(schema, indent=2)
        text = (
            "Extract every field from the attached document page image(s) according to the JSON schema below.\n\n"
            "JSON schema:\n"
            f"{schema_text}\n\n"
            "Return only one valid JSON object matching the schema. Do not wrap it in markdown fences.\n\n"
            f"{self._user_instruction}"
        )
        content.append({"type": "text", "text": text})
        return content

    @staticmethod
    def _collect_refs(node: Any, out: set[str]) -> None:
        """Collect every ``#/$defs/<name>`` (or ``definitions``) target in a subtree."""
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/"):
                out.add(ref.rsplit("/", 1)[-1])
            for v in node.values():
                VLLMExtractProvider._collect_refs(v, out)
        elif isinstance(node, list):
            for v in node:
                VLLMExtractProvider._collect_refs(v, out)

    @classmethod
    def _gc_defs(cls, schema: dict[str, Any]) -> dict[str, Any]:
        """Drop ``$defs``/``definitions`` entries nothing reachable references.

        Extract schemas keep one shared definitions block, so pruning properties
        alone barely shrinks the payload — the definitions they pointed at stay
        behind. Resolve which are still reachable (transitively) and drop the rest.
        """
        out = dict(schema)
        for key in ("$defs", "definitions"):
            defs = out.get(key)
            if not isinstance(defs, dict) or not defs:
                continue
            body = {k: v for k, v in out.items() if k not in ("$defs", "definitions")}
            reachable: set[str] = set()
            cls._collect_refs(body, reachable)
            frontier = list(reachable)
            while frontier:
                name = frontier.pop()
                target = defs.get(name)
                if target is None:
                    continue
                found: set[str] = set()
                cls._collect_refs(target, found)
                for f in found - reachable:
                    reachable.add(f)
                    frontier.append(f)
            out[key] = {k: v for k, v in defs.items() if k in reachable}
        return out

    @staticmethod
    def _prune_schema(schema: dict[str, Any]) -> dict[str, Any] | None:
        """Drop the trailing half of the schema's top-level properties.

        Some ground-truth schemas (full-coverage tax forms) serialize to more
        tokens than the whole context window, so the request can never fit no
        matter how the images are handled. Asking for fewer fields is the same
        bargain we already make with pages and output tokens: a partial
        extraction scores what it found instead of failing the document.
        Returns None when there is nothing left to prune.
        """
        props = schema.get("properties")
        if not isinstance(props, dict) or len(props) <= 1:
            return None
        keys = list(props)
        keep = keys[: max(1, len(keys) // 2)]
        pruned = dict(schema)
        pruned["properties"] = {k: props[k] for k in keep}
        required = schema.get("required")
        if isinstance(required, list):
            pruned["required"] = [r for r in required if r in keep]
        # Dropping properties orphans the definitions they referenced; without
        # this the payload barely shrinks.
        return VLLMExtractProvider._gc_defs(pruned)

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
    ) -> Any:
        # Build the request as a dict[str, Any] and splat it in: the OpenAI SDK's
        # typed create() overloads reject our list/dict message+response_format
        # shapes under strict mypy, and passing **kwargs sidesteps that (same
        # approach as deepseek_extract / glm_extract).
        kwargs: dict[str, Any] = {
            "model": self._model,
            "temperature": self._temperature,
            "messages": [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": self._build_user_content(page_images, schema, compact_schema)},
            ],
            "response_format": self._response_format(schema),
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        return self._client.chat.completions.create(
            **kwargs,
            timeout=min(self._timeout_s, execution_budget().remaining()),
        )

    def _parse_response(self, response: Any, max_tokens: int | None) -> dict[str, Any]:
        choice = response.choices[0]
        finish_reason = getattr(choice, "finish_reason", None)
        original = getattr(choice.message, "content", "") or ""
        content = _THINK_RE.sub("", original, count=1)
        usage = self._extract_usage(response)
        return {
            **parse_model_json(content, finish_reason, original=original, usage=usage),
            "model": self._model,
            "usage": usage,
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
            return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        input_tokens = getattr(usage, "prompt_tokens", None) or getattr(usage, "input_tokens", None) or 0
        output_tokens = getattr(usage, "completion_tokens", None) or getattr(usage, "output_tokens", None) or 0
        total_tokens = getattr(usage, "total_tokens", None) or input_tokens + output_tokens
        return {
            "input_tokens": int(input_tokens),
            "output_tokens": int(output_tokens),
            "total_tokens": int(total_tokens),
        }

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

    _DOWNSCALE_FACTOR = 0.75
    _MAX_DOWNSCALE_ROUNDS = 4
    # Above this page count, dropping trailing pages is cheaper than resizing
    # every page (and is the path already validated on the 192-page documents).
    _DROP_BEFORE_SCALE_PAGES = 16
    # ~25k tokens of schema text: past this the schema, not the pages, is what
    # blows the context, so shrink it before touching the images.
    _HUGE_SCHEMA_CHARS = 100_000
    _MAX_SCHEMA_PRUNE_ROUNDS = 12

    @classmethod
    def _downscale_page_images(cls, page_images: list[str]) -> list[str]:
        """Return the pages re-encoded at ``_DOWNSCALE_FACTOR`` linear scale."""
        from PIL import Image

        out: list[str] = []
        for b64 in page_images:
            img = Image.open(io.BytesIO(base64.b64decode(b64)))
            w, h = img.size
            new_size = (max(64, int(w * cls._DOWNSCALE_FACTOR)), max(64, int(h * cls._DOWNSCALE_FACTOR)))
            resized = img.resize(new_size)
            buf = io.BytesIO()
            resized.save(buf, format="PNG")
            out.append(base64.b64encode(buf.getvalue()).decode("utf-8"))
        return out

    _CONTEXT_ERROR_MARKERS = (
        "context length",
        "maximum model length",
        "context window",
        "longer than the maximum",
        "too many tokens",
    )

    def _call_api_fitting_context(self, schema: dict[str, Any], page_images: list[str]) -> dict[str, Any]:
        """Fit rejected requests within one document budget. The first completion is final."""
        pages = page_images
        compact = False
        scale_rounds = prune_rounds = 0
        cap = self._max_tokens
        first_error = None
        with execution_budget().activate():
            while True:
                try:
                    response = self._call_api(schema, pages, cap, compact)
                    break
                except Exception as exc:
                    message = str(exc)
                    if not any(marker in message.lower() for marker in self._CONTEXT_ERROR_MARKERS):
                        raise

                    # An explicit output reservation can overflow even when every input token fits.
                    if cap is not None:
                        remaining = self._remaining_context(message)
                        if remaining is not None and 0 < remaining[0] < cap:
                            tokens, exact = remaining
                            cap = tokens if exact else None
                            continue

                    if first_error is None:
                        first_error = message
                    cap = self._max_tokens
                    if not compact and len(json.dumps(schema)) > self._HUGE_SCHEMA_CHARS:
                        compact = True
                        continue
                    if compact and prune_rounds < self._MAX_SCHEMA_PRUNE_ROUNDS:
                        smaller = self._prune_schema(schema)
                        if smaller is not None:
                            schema = smaller
                            prune_rounds += 1
                            continue

                    if len(pages) <= self._DROP_BEFORE_SCALE_PAGES and scale_rounds < self._MAX_DOWNSCALE_ROUNDS:
                        pages = self._downscale_page_images(pages)
                        scale_rounds += 1
                    elif len(pages) > 1:
                        pages = pages[: len(pages) * 3 // 4]
                    else:
                        raise

        result = self._parse_response(response, cap)
        if cap is not None and cap != self._max_tokens:
            result["max_tokens_fitted"] = cap
        if first_error is not None:
            result.update(
                full_input_error=first_error,
                pages_truncated=len(page_images) - len(pages),
                pages_sent=len(pages),
                schema_pruned_rounds=prune_rounds,
                schema_fields_sent=len(schema.get("properties", {})),
                image_downscale_rounds=scale_rounds,
            )
            if len(pages) < len(page_images) or scale_rounds > 0 or prune_rounds > 0:
                result["truncated"] = True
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
            page_images = self._render_page_images(file_path)
            raw_output = self._call_api_fitting_context(schema, page_images)
        except (ProviderPermanentError, ProviderTransientError, ProviderConfigError):
            raise
        except Exception as e:
            error_str = str(e).lower()
            transient_keywords = (
                "timeout",
                "network",
                "connection",
                "503",
                "502",
                "504",
                "429",
                "rate limit",
                "rate_limit",
                # A self-hosted vLLM web endpoint can drop a request in flight
                # (observed as HTTP 408 with body "Missing request, possibly due
                # to expiry or cancellation"); an immediate retry succeeds.
                "408",
                "missing request",
                # A vLLM engine crash (e.g. CUDA OOM under a heavy multi-image
                # batch) 500s every in-flight request at once; the container
                # restarts and an immediate retry succeeds, so treat these as
                # transient rather than failing the documents.
                "enginecore",
                "internal server error",
                "internalservererror",
                "terminated by signal",
                "lost track of input",
            )
            if any(keyword in error_str for keyword in transient_keywords):
                raise ProviderTransientError(f"Transient error during vLLM extraction: {e}") from e
            raise ProviderPermanentError(f"Error during vLLM extraction: {e}") from e

        completed_at = datetime.now()
        latency_ms = int((completed_at - started_at).total_seconds() * 1000)

        usage = raw_output["usage"]
        input_tokens = int(usage.get("input_tokens", 0) or 0)
        output_tokens = int(usage.get("output_tokens", 0) or 0)
        extract_cost_usd = (
            input_tokens / 1_000_000 * self._input_price_per_1m + output_tokens / 1_000_000 * self._output_price_per_1m
        )
        cost_usd = extract_cost_usd
        num_pages = page_count(file_path)

        raw_output["extract_cost_usd"] = extract_cost_usd
        raw_output["cost_usd"] = cost_usd
        raw_output["cost_exceeded_budget"] = self._max_cost_usd is not None and cost_usd > self._max_cost_usd
        raw_output["num_pages"] = num_pages
        if num_pages > 0:
            raw_output["cost_per_page_usd"] = cost_usd / num_pages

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
