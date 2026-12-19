"""Extract providers loaded by the registry on first use.

Imports are best-effort so a core ExtractBench install does not require
optional provider SDKs such as ``extend-ai``; failures that originate inside
this package are logged loudly instead of being skipped.
"""

import functools
import importlib
import logging

logger = logging.getLogger(__name__)

_PROVIDER_MODULES = [
    "agy_extract",
    "anthropic_direct",
    "azure_content_understanding",
    "claude_code_extract",
    "codebuddy_extract",
    "codex_code_extract",
    "codex_deepseek_extract",
    "collaborative_direct",
    "datalab",
    "deepseek_extract",
    "deepseek_oneshot_extract",
    "extend",
    "extend_operator",
    "gemini_direct",
    "gemini_cli_extract",
    "glm_extract",
    "glm_zai_extract",
    "kimi_extract",
    "landingai",
    "landingai_v2",
    "lift",
    "llamaextract_v2_api",
    "mistral_extract",
    "muse_code_extract",
    "nuextract3_extract",
    "openai_responses",
    "kynex",
    "pageindex",
    "parseur",
    "pi_extract",
    "pulse",
    "reducto",
    "sarvam",
    "table_codegen_extract",
    "text_only",
    "vllm_extract",
]


@functools.cache
def load_providers() -> None:
    """Register providers once so missing optional SDKs are only tried on first use."""
    for module in _PROVIDER_MODULES:
        try:
            importlib.import_module(f"extract_bench.inference.providers.extract.{module}")
        except ImportError as exc:
            # A missing third-party SDK is expected on a core-only install; a
            # failure originating inside this package is a packaging bug and must
            # be loud, not silently skipped.
            if exc.name is not None and exc.name.startswith("extract_bench"):
                logger.warning("Extract provider %s failed to import: %s", module, exc)
            else:
                logger.debug("Skipping extract provider %s (missing dependency)", module)
