"""Extract providers loaded by the registry on first use.

Imports are best-effort so a core ExtractBench install does not require
optional provider SDKs such as ``extend-ai``; failures that originate inside
this package are logged loudly instead of being skipped.
"""

import functools
import importlib
import logging
from collections.abc import Mapping
from typing import Final

logger = logging.getLogger(__name__)

PROVIDER_EXTRAS: Final[Mapping[str, str]] = {
    "agy_extract": "google-gemini-antigravity",
    "anthropic_extract": "anthropic-claude",
    "claude_code_extract": "anthropic-claude-claude-code",
    "codebuddy_extract": "tencent-hy-codebuddy",
    "codex_code_extract": "openai-gpt-codex",
    "datalab_extract": "datalab",
    "deepseek_pdf_extract": "deepseek",
    "docextract": "docextract",
    "extend": "extend",
    "extend_operator": "extend-operator",
    "gemini_cli_extract": "google-gemini-cli",
    "gemini_extract": "google-gemini",
    "glm_zai_extract": "zai-glm",
    "kimi_moonshot_extract": "moonshot-kimi",
    "kynex_extract": "kynex",
    "landingai_ade_v2_extract": "landingai",
    "lift_extract": "lift",
    "llamaextract_v2": "llamaextract",
    "mistral_extract": "mistral",
    "muse_code_extract": "meta-muse-code",
    "nuextract3_extract": "nuextract3",
    "openai_extract": "openai-gpt",
    "pageindex": "pageindex",
    "parseur": "parseur",
    "pi_extract": "tencent-hy-pi",
    "pulse_extract": "pulse",
    "reducto_extract": "reducto",
    "sarvam_extract": "sarvam",
    "vllm_extract": "vllm",
}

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
    "deepseek_oneshot_extract",
    "docextract",
    "extend",
    "extend_operator",
    "gemini_direct",
    "gemini_cli_extract",
    "glm_zai_extract",
    "kimi_extract",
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
