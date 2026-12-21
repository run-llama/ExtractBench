"""Self-hosted OpenAI-compatible vision models."""

import os
import re
from typing import Any

from extract_bench.inference.limits import ExecutionBudget
from extract_bench.inference.providers.base import ProviderConfigError
from extract_bench.inference.providers.extract.chat_extract import PageImageChatProvider
from extract_bench.inference.providers.registry import register_provider

_THINK_RE = re.compile(r"^\s*<think>.*?(?:</think>\s*|\Z)", re.DOTALL)


@register_provider("vllm_extract")
class VLLMExtractProvider(PageImageChatProvider):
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

    LABEL = "vllm_extract"
    DEFAULT_MODEL = ""
    API_KEY_ENV = "VLLM_API_KEY"
    BASE_URL = ""
    RATES = {}
    PRICING_BASIS = "self_hosted"

    def __init__(self, provider_name: str, base_config: dict[str, Any] | None = None) -> None:
        cfg = dict(base_config or {})
        env = cfg.get("endpoint_env_var")
        url = cfg.get("server_url") or (os.getenv(env) if env else None)
        if not url or not cfg.get("model"):
            raise ProviderConfigError(f"vllm_extract requires model and server_url{f' or {env}' if env else ''}")
        self._server_url = str(url).rstrip("/")
        cfg["base_url"] = f"{self._server_url}/v1"
        # Self-hosted deployments may disable authentication and token billing.
        cfg["api_key"] = os.getenv(cfg.get("api_key_env", self.API_KEY_ENV)) or "dummy"
        cfg.setdefault("input_price_per_1m", 0.0)
        cfg.setdefault("output_price_per_1m", 0.0)
        if "timeout" in cfg:
            cfg.setdefault("timeout_s", cfg["timeout"])
        super().__init__(provider_name, cfg)
        self._structured_output = bool(cfg.get("structured_output", True))
        self._schema_name = cfg.get("schema_name", "extraction")
        self._strict = bool(cfg.get("strict", False))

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

    def _answer(self, content: str) -> str:
        return _THINK_RE.sub("", content, count=1)

    def _settings(self, cap: int | None) -> dict[str, Any]:
        return {
            "provider": self.LABEL,
            "server_url": self._server_url,
            "dpi": self._dpi,
            "max_pages": self._max_pages,
            "max_tokens": cap,
            "temperature": self._temperature,
            "structured_output": self._structured_output,
            "additional_properties_false": self._additional_properties_false,
            "strict": self._strict,
            "max_cost_usd": self._max_cost_usd,
            "input_price_per_1m": self._input_price_per_1m,
            "output_price_per_1m": self._output_price_per_1m,
        }

    def _extract_usage(self, response: Any) -> dict[str, int]:
        usage = super()._extract_usage(response)
        usage.pop("cached_input_tokens", None)
        return usage

    _CTX_LIMIT_RE = re.compile(r"maximum (?:context|model) length is (\d+)", re.IGNORECASE)
    _CTX_INPUT_RE = re.compile(
        r"(?:has|contains|have)\s+(?P<lower_bound>at least )?(?P<count>\d+)\s+(?:input|prompt) tokens", re.IGNORECASE
    )

    def _context_headroom(
        self, error: Exception, messages: list[dict[str, Any]], budget: ExecutionBudget
    ) -> tuple[int, bool] | None:
        """Return remaining tokens and whether the input count was exact."""
        message = str(error)
        limit = self._CTX_LIMIT_RE.search(message)
        inp = self._CTX_INPUT_RE.search(message)
        if not limit or not inp:
            return None
        return int(limit.group(1)) - int(inp["count"]), inp["lower_bound"] is None
