"""Extract pipelines - structured data extraction from documents.

The registered set covers LlamaExtract tiers, one-shot VLM/LLM APIs, two-stage
(parse -> text extract) baselines, coding agents, commercial extraction APIs,
and open-weight pipelines.
"""

from collections.abc import Mapping
from typing import Any, Final

from extract_bench.inference.limits import EXTRACT_HARD_TIMEOUT_S
from extract_bench.inference.providers.extract.citations import REDUCTO_CONFIDENCE_SIGNAL_TYPE
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.product import ProductType

PROVIDER_EXTRAS: Final[Mapping[str, str]] = {
    "agy_extract": "google-gemini-antigravity",
    "anthropic_extract": "anthropic-claude",
    "claude_code_extract": "anthropic-claude-claude-code",
    "codebuddy_extract": "tencent-hy-codebuddy",
    "codex_code_extract": "openai-gpt-codex",
    "datalab_extract": "datalab",
    "deepseek_oneshot_extract": "deepseek-flash",
    "deepseek_pdf_extract": "deepseek-flash-native-pdf",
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


def _pipeline_spec(
    *,
    pipeline_name: str,
    provider_name: str,
    config: Mapping[str, Any] | None = None,
) -> PipelineSpec:
    provider_config = {} if config is None else dict(config)
    # Providers use different names for the document budget. Keep registration
    # overrides consistent with the runner's fixed deadline.
    for key in ("timeout", "timeout_s", "api_timeout_s", "run_timeout", "job_timeout", "poll_timeout"):
        if key in provider_config and provider_config[key] != EXTRACT_HARD_TIMEOUT_S:
            raise ValueError(f"{pipeline_name}: {key} must equal {EXTRACT_HARD_TIMEOUT_S}s")
    return PipelineSpec(
        pipeline_name=pipeline_name,
        provider_name=provider_name,
        product_type=ProductType.EXTRACT,
        config=provider_config,
    )


def register_extract_pipelines(register_fn) -> None:  # type: ignore[no-untyped-def]
    """Register the public extract pipeline roster."""

    # =========================================================================
    # LlamaExtract (hosted V2 extract API, /api/v2/extract)
    # =========================================================================

    for _tier in ("cost_effective", "agentic", "agentic_plus"):
        register_fn(
            _pipeline_spec(
                pipeline_name=f"llamaextract_{_tier}",
                provider_name="llamaextract_v2",
                config={
                    "tier": _tier,
                    "extract_version": "2.6",
                    "cite_sources": True,
                    "confidence_scores": True,
                },
            )
        )

    register_fn(
        _pipeline_spec(
            pipeline_name="llamaextract_agentic_plus_max_effort",
            provider_name="llamaextract_v2",
            config={
                "tier": "agentic_plus",
                "effort": "max",
                "extract_version": "latest",
                "extraction_target": "per_doc",
                "confidence_scores": True,
                "cite_sources": True,
            },
        )
    )

    # =========================================================================
    # One-shot VLM/LLM APIs (schema-guided structured output over the file)
    # =========================================================================

    register_fn(
        _pipeline_spec(
            pipeline_name="openai_gpt_6_astra_reasoning_low_extract_oneshot_structured_output_file",
            provider_name="openai_extract",
            config={
                "model": "gpt-6-astra",
                "additional_properties_false": True,
                "reasoning_effort": "low",
            },
        )
    )

    register_fn(
        _pipeline_spec(
            pipeline_name="openai_gpt_5_4_extract_oneshot_structured_output_file",
            provider_name="openai_extract",
            config={
                "model": "gpt-5.4",
                "additional_properties_false": True,
            },
        )
    )

    register_fn(
        _pipeline_spec(
            pipeline_name="openai_gpt_5_4_nano_extract_oneshot_structured_output_file",
            provider_name="openai_extract",
            config={
                "model": "gpt-5.4-nano",
                "additional_properties_false": True,
            },
        )
    )

    register_fn(
        _pipeline_spec(
            pipeline_name="gemini_3_5_flash_extract_oneshot_structured_output_file",
            provider_name="gemini_extract",
            config={
                "model": "gemini-3.5-flash",
                "additional_properties_false": True,
                "thinking_level": "low",
            },
        )
    )

    register_fn(
        _pipeline_spec(
            pipeline_name="gemini_3_6_flash_extract_oneshot_structured_output_file",
            provider_name="gemini_extract",
            config={
                "model": "gemini-3.6-flash",
                "additional_properties_false": True,
                "thinking_level": "medium",
            },
        )
    )

    register_fn(
        _pipeline_spec(
            pipeline_name="gemini_3_7_flash_extract_oneshot_structured_output_file",
            provider_name="gemini_extract",
            config={
                "model": "gemini-3.7-flash",
                "additional_properties_false": True,
                "thinking_level": "medium",
            },
        )
    )

    register_fn(
        _pipeline_spec(
            pipeline_name="gemini_3_8_flash_extract_oneshot_structured_output_file",
            provider_name="gemini_extract",
            config={
                "model": "gemini-3.8-flash",
                "additional_properties_false": True,
                "thinking_level": "low",
            },
        )
    )

    register_fn(
        _pipeline_spec(
            pipeline_name="anthropic_haiku_4_5_extract_oneshot_structured_output_file",
            provider_name="anthropic_extract",
            config={
                "model": "claude-haiku-4-5-20251001",
                "additional_properties_false": True,
                "all_properties_required": True,
            },
        )
    )

    for family in ("opus", "sonnet"):
        register_fn(
            _pipeline_spec(
                pipeline_name=f"anthropic_{family}_5_6_extract_oneshot_structured_output_file",
                provider_name="anthropic_extract",
                config={
                    "model": f"claude-{family}-5-6",
                    "max_tokens": 128_000,
                    "thinking": {"type": "adaptive", "display": "summarized"},
                    "effort": "medium",
                    "stream": True,
                    "additional_properties_false": True,
                    "all_properties_required": True,
                },
            )
        )

    # GLM-5.3-flash (z.ai): the raw document goes straight to the VLM in a
    # file_url block over the OpenAI-compatible chat API; structured output via
    # response_format=json_object with the schema in the prompt.
    register_fn(
        _pipeline_spec(
            pipeline_name="glm_5_3_flash_extract_oneshot_structured_output_file",
            provider_name="glm_zai_extract",
            config={
                "model": "glm-5.3-flash",
                "capture_response": True,
                "additional_properties_false": True,
            },
        )
    )

    register_fn(
        _pipeline_spec(
            pipeline_name="glm_5_4_extract_oneshot_structured_output_file",
            provider_name="glm_zai_extract",
            config={
                "model": "glm-5.4",
                "capture_response": True,
                "additional_properties_false": True,
                "temperature": 1.0,
                # Pin the documented Z.ai default for the benchmark baseline.
                "reasoning_effort": "max",
            },
        )
    )

    # Mistral's native Chat API accepts the original PDF and processes it with Document QnA.
    for _variant in ("flash", "nano"):
        register_fn(
            _pipeline_spec(
                pipeline_name=f"mistral_5_{_variant}_extract_oneshot_structured_output_file",
                provider_name="mistral_extract",
                config={
                    "model": f"mistral-5-0-{_variant}",
                    "additional_properties_false": True,
                },
            )
        )

    # Keep the historical image route reproducible alongside native file parsing.
    for route, provider, options in (
        ("native_pdf_", "deepseek_pdf_extract", {"thinking": "enabled"}),
        ("", "deepseek_oneshot_extract", {"thinking": "disabled", "dpi": 150}),
    ):
        register_fn(
            _pipeline_spec(
                pipeline_name=f"deepseek_v4_1_flash_{route}extract_oneshot_structured_output_file",
                provider_name=provider,
                config={
                    "model": "deepseek-flash",
                    "additional_properties_false": True,
                    **options,
                },
            )
        )

    # =========================================================================
    # Two-stage baselines (LlamaParse agentic markdown -> text extract)
    # =========================================================================
    # Same models and structured-output settings as the *_oneshot_*_file
    # pipelines above, but the model receives per-page parsed markdown as text
    # instead of the uploaded/inlined file. cost_usd totals parse + extract,
    # with parse_cost_usd / extract_cost_usd breakdowns.

    for _prefix, _provider_name, _model_config in (
        ("openai_gpt_5_4", "openai_extract", {"model": "gpt-5.4"}),
        ("openai_gpt_5_4_nano", "openai_extract", {"model": "gpt-5.4-nano"}),
        ("gemini_3_5_flash", "gemini_extract", {"model": "gemini-3.5-flash", "thinking_level": "low"}),
        (
            "gemini_3_6_flash",
            "gemini_extract",
            {"model": "gemini-3.6-flash", "thinking_level": "medium"},
        ),
        (
            "gemini_3_7_flash",
            "gemini_extract",
            {"model": "gemini-3.7-flash", "thinking_level": "medium"},
        ),
        (
            "anthropic_haiku_4_5",
            "anthropic_extract",
            {"model": "claude-haiku-4-5-20251001", "all_properties_required": True},
        ),
    ):
        register_fn(
            _pipeline_spec(
                pipeline_name=f"{_prefix}_extract_twostage_parse_agentic_structured_output_text",
                provider_name=_provider_name,
                config={
                    **_model_config,
                    "additional_properties_false": True,
                    "input_mode": "parsed_text",
                    "parse_source": {
                        "type": "llamaparse",
                        "tier": "agentic",
                        "version": "latest",
                    },
                },
            )
        )

    # =========================================================================
    # Coding agents driving extraction (agentic CLI loops)
    # =========================================================================

    # The runner requires a pinned CLI and a fresh container per document.
    register_fn(
        _pipeline_spec(
            pipeline_name="gemini_cli_extract_gemini_4_argon_medium_thinking_vision_evidence",
            provider_name="gemini_cli_extract",
            config={"model": "gemini-4-argon", "thinking_level": "medium", "evidence_mode": True},
        )
    )
    register_fn(
        _pipeline_spec(
            pipeline_name="gemini_cli_extract_gemini_4_hydrogen_high_thinking_vision_evidence",
            provider_name="gemini_cli_extract",
            config={"model": "gemini-4-hydrogen", "thinking_level": "high", "evidence_mode": True},
        )
    )
    # Antigravity CLI (`agy`), Google's other coding agent, on the Gemini API through
    # the same recorder and prompt as Gemini CLI. agy's model ID carries the thinking level.
    register_fn(
        _pipeline_spec(
            pipeline_name="agy_extract_gemini_4_hydrogen_high_thinking_vision_evidence",
            provider_name="agy_extract",
            config={"model": "gemini-4-hydrogen-high", "evidence_mode": True},
        )
    )
    register_fn(
        _pipeline_spec(
            pipeline_name="claude_code_extract_opus_4_8",
            provider_name="claude_code_extract",
            config={"model": "claude-opus-4-8"},
        )
    )
    register_fn(
        _pipeline_spec(
            pipeline_name="claude_code_extract_opus_4_8_evidence",
            provider_name="claude_code_extract",
            config={"model": "claude-opus-4-8", "evidence_mode": True},
        )
    )
    # Opus 5.5 needs Claude Code CLI 2.1.280 or newer; older releases reject
    # the model id with a 400 before any document is read.
    register_fn(
        _pipeline_spec(
            pipeline_name="claude_code_extract_opus_5_5",
            provider_name="claude_code_extract",
            config={"model": "claude-opus-5-5"},
        )
    )
    register_fn(
        _pipeline_spec(
            pipeline_name="claude_code_extract_opus_5_5_evidence",
            provider_name="claude_code_extract",
            config={"model": "claude-opus-5-5", "evidence_mode": True},
        )
    )
    register_fn(
        _pipeline_spec(
            pipeline_name="claude_code_extract_sonnet_5_5_evidence",
            provider_name="claude_code_extract",
            config={"model": "claude-sonnet-5-5", "evidence_mode": True},
        )
    )

    for family in ("opus", "sonnet"):
        for evidence in (False, True):
            suffix = "_evidence" if evidence else ""
            register_fn(
                _pipeline_spec(
                    pipeline_name=f"claude_code_extract_{family}_5_6{suffix}",
                    provider_name="claude_code_extract",
                    config={"model": f"claude-{family}-5-6", "evidence_mode": evidence},
                )
            )

    for _model_slug, _model, _reasoning_effort in (
        ("gpt_5_4", "gpt-5.4", "low"),
        ("gpt_5_5", "gpt-5.5", "low"),
        ("gpt_5_5", "gpt-5.5", "high"),
    ):
        register_fn(
            _pipeline_spec(
                pipeline_name=f"codex_code_extract_{_model_slug}_{_reasoning_effort}",
                provider_name="codex_code_extract",
                config={
                    "model": _model,
                    "reasoning_effort": _reasoning_effort,
                },
            )
        )

    for _pipeline_name, _model in (
        ("codex_code_extract_gpt_5_5_low_evidence", "gpt-5.5"),
        ("codex_code_extract_gpt_5_6_sol_low_evidence", "gpt-5.6-sol"),
        ("codex_code_extract_gpt_5_6_terra_low_evidence", "gpt-5.6-terra"),
    ):
        register_fn(
            _pipeline_spec(
                pipeline_name=_pipeline_name,
                provider_name="codex_code_extract",
                config={
                    "model": _model,
                    "reasoning_effort": "low",
                    "evidence_mode": True,
                },
            )
        )

    register_fn(
        _pipeline_spec(
            pipeline_name="codex_code_extract_gpt_5_6_luna_medium_evidence",
            provider_name="codex_code_extract",
            config={
                "model": "gpt-5.6-luna",
                "reasoning_effort": "medium",
                "evidence_mode": True,
            },
        )
    )

    # GPT-6 evidence sweep, same unrestricted config as the Luna pipeline above.
    for _gpt6_slug, _gpt6_model, _gpt6_efforts in (
        ("gpt_6_astra", "gpt-6-astra", ("xhigh",)),
        ("gpt_6_luna", "gpt-6-luna", ("medium", "high", "xhigh")),
        ("gpt_6_sol", "gpt-6-sol", ("low", "medium", "high")),
        ("gpt_6_1_sol", "gpt-6.1-sol", ("low", "medium", "high", "xhigh")),
        ("gpt_6_1_terra", "gpt-6.1-terra", ("low", "medium")),
    ):
        for _reasoning_effort in _gpt6_efforts:
            register_fn(
                _pipeline_spec(
                    pipeline_name=f"codex_code_extract_{_gpt6_slug}_{_reasoning_effort}_evidence",
                    provider_name="codex_code_extract",
                    config={
                        "model": _gpt6_model,
                        "reasoning_effort": _reasoning_effort,
                        "evidence_mode": True,
                    },
                )
            )

    # GPT-6 Luna with a short prompt addendum. On ExtractBench Luna sometimes
    # exits without writing output.json: it declines to return unverified OCR,
    # refuses tax returns as sensitive, or stops for a field it thought needed
    # the web. The plain pipelines above keep the shared prompt.
    _luna_prompt_opt_instructions = (
        "Always write ./output.json and ./citations.json before stopping, even if some values are "
        "uncertain; never ask for confirmation. These are public documents and extracting them, "
        "including names, IDs and amounts, is authorized. No field needs web access; use null for "
        "anything the document does not state."
    )
    for _reasoning_effort in ("low", "medium", "high", "xhigh"):
        register_fn(
            _pipeline_spec(
                pipeline_name=f"codex_code_extract_gpt_6_luna_{_reasoning_effort}_evidence_prompt_opt",
                provider_name="codex_code_extract",
                config={
                    "model": "gpt-6-luna",
                    "reasoning_effort": _reasoning_effort,
                    "evidence_mode": True,
                    "extra_instructions": _luna_prompt_opt_instructions,
                },
            )
        )

    # TokenHub list prices in USD per million tokens.
    # https://www.tencentcloud.com/document/product/1300/78937
    hy4_prices = {
        "input_price_per_1m": 0.834,
        "output_price_per_1m": 2.501,
        "cache_read_price_per_1m": 0.042,
    }
    hy4_flash_prices = {
        "input_price_per_1m": 0.07,
        "output_price_per_1m": 0.281,
        "cache_read_price_per_1m": 0.003,
    }

    # Pi takes the total context window including output. Hy4 defaults to high reasoning.
    register_fn(
        _pipeline_spec(
            pipeline_name="pi_extract_hy4_vision_evidence",
            provider_name="pi_extract",
            config={
                "model": "hy4",
                "base_url": "https://tokenhub-intl.tencentcloudmaas.com/v1",
                "provider_label": "tencent-tokenhub",
                "api_key_env": "TENCENT_TOKENHUB_API_KEY",
                # https://cloud.tencent.com/tokenhub/hy4 (1024K context, 64K output).
                "context_window": 1_048_576,
                "max_tokens": 65_536,
                **hy4_prices,
                "reasoning_effort": "high",
                "enable_vision": True,
                "evidence_mode": True,
                "extra_instructions": (
                    "Note: this model CAN see images. If the text layer is missing, garbled, or a region is an "
                    "image (scanned page, table rendered as a picture), render that page or region to PNG "
                    "(pdftoppm or PyMuPDF) and use the read tool on the PNG file to view it, then extract from "
                    "what you see. Prefer text tools (pdftotext -layout / PyMuPDF) first when a usable text "
                    "layer exists. Work decisively: batch work into scripts instead of many small commands, and "
                    "never re-run a command that already succeeded."
                ),
            },
        )
    )

    for model, prices in (("hy4", hy4_prices), ("hy4-flash", hy4_flash_prices)):
        register_fn(
            _pipeline_spec(
                pipeline_name=f"codebuddy_extract_{model.replace('-', '_')}_evidence",
                provider_name="codebuddy_extract",
                config={
                    "model": model,
                    "url": "https://tokenhub-intl.tencentcloudmaas.com/v1/chat/completions",
                    "api_key_env": "TENCENT_TOKENHUB_API_KEY",
                    **prices,
                    "enable_vision": True,
                    "evidence_mode": True,
                },
            )
        )

    # Muse Code, Meta's coding agent, running Muse Ember headless with page and
    # box citations. Prices are Meta's list rates in USD per million tokens.
    for _ember_slug, _ember_model, _ember_efforts in (
        ("ember_1_0", "muse-ember-1.0", ("high",)),
        ("ember_1_1", "muse-ember-1.1", ("high", "xhigh", "max")),
    ):
        for _reasoning_effort in _ember_efforts:
            register_fn(
                _pipeline_spec(
                    pipeline_name=f"muse_code_extract_{_ember_slug}_{_reasoning_effort}_evidence",
                    provider_name="muse_code_extract",
                    config={
                        "model": _ember_model,
                        "reasoning_effort": _reasoning_effort,
                        "evidence_mode": True,
                    },
                )
            )

    # =========================================================================
    # Commercial extraction APIs
    # =========================================================================

    reducto_config = {
        "citations": True,
        "array_extract": False,
        REDUCTO_CONFIDENCE_SIGNAL_TYPE: "continuous",
    }
    register_fn(
        _pipeline_spec(
            pipeline_name="reducto_extract",
            provider_name="reducto_extract",
            config=reducto_config,
        )
    )
    register_fn(
        _pipeline_spec(
            pipeline_name="reducto_deep_extract",
            provider_name="reducto_extract",
            config={**reducto_config, "deep_extract": True},
        )
    )

    # Operator manages review, multimodal, arrays, and chunking itself.
    # Its current API itemizes the variable agent charge in usage.breakdown.
    # Word-level citations: the default mode often boxes the whole line
    # around a value, which fails IoU against word-level GT evidence.
    register_fn(
        _pipeline_spec(
            pipeline_name="extend_extract_operator",
            provider_name="extend_operator",
            config={
                "api_version": "2026-02-09",
                "baseProcessor": "extraction_operator",
                "baseVersion": "0.2.0",
                "usd_per_credit": 0.01,
                "parseConfig": {"engine": "parse_performance", "engineVersion": "2.5.0"},
                "advancedOptions": {"citationsEnabled": True, "citationMode": "word"},
            },
        )
    )

    register_fn(
        _pipeline_spec(
            pipeline_name="extend_extract",
            provider_name="extend",
            config={
                "baseProcessor": "extraction_performance",
                "usd_per_credit": 0.01,
                "api_version": "2026-02-09",
                "async_run": True,
                "advancedOptions": {
                    "citationsEnabled": True,
                    "citationMode": "line",
                    "arrayCitationStrategy": "property",
                    "advancedFigureParsingEnabled": True,
                    "reviewAgent": {"enabled": True},
                },
            },
        )
    )

    # Runs via Extend's async API (create + poll) rather than sync=True. The
    # large_array_max_context multi-pass is exactly the workload that outlives
    # the synchronous 5-minute cap; the sync path's client-timeout -> retry loop
    # would start a fresh billed run per attempt, so long documents timed out
    # and were recorded as failures. Polling a single created run to completion
    # removes both the wall-clock cap and the re-billing.
    register_fn(
        _pipeline_spec(
            pipeline_name="extend_extract_max",
            provider_name="extend",
            config={
                "baseProcessor": "extraction_performance",
                "usd_per_credit": 0.01,
                "api_version": "2026-02-09",
                "async_run": True,
                "advancedOptions": {
                    "citationsEnabled": True,
                    "citationMode": "line",
                    "arrayCitationStrategy": "property",
                    "advancedFigureParsingEnabled": True,
                    "reviewAgent": {"enabled": True},
                    "arrayStrategy": {"type": "large_array_max_context"},
                },
            },
        )
    )

    # LandingAI ADE v2: DPT-3 Pro Parse Jobs + v2 Extract Jobs, pinned snapshots,
    # grounding on (the API default) so extraction ranges map to page boxes.
    register_fn(
        _pipeline_spec(
            pipeline_name="landingai_ade_v2_extract",
            provider_name="landingai_ade_v2_extract",
            config={
                "parse_model": "dpt-3-pro-20261111",
                "model": "extract-20261111",
                "grounding": True,
                "service_tier": "standard",
            },
        )
    )

    # Parseur (REST API, one mailbox per schema, upload + poll).
    register_fn(
        _pipeline_spec(
            pipeline_name="parseur_extract_v3_vision",
            provider_name="parseur",
            config={
                "ai_engine": "GCP_AI_2",  # AI Vision engine v3
                # List price of the plan covering 3k-10k pages/month (https://parseur.com/pricing).
                "price_per_page_usd": 0.05,
            },
        )
    )
    register_fn(
        _pipeline_spec(
            pipeline_name="parseur_extract_v4",
            provider_name="parseur",
            config={
                "ai_engine": "GCP_AI_4",  # AI engine v4
                # Where each value is printed, as citations.
                "field_locations": True,
                # The same list price as v3 (https://parseur.com/pricing), the citations included.
                "price_per_page_usd": 0.05,
            },
        )
    )

    # PageIndex Page Extract 2 (REST API: a job started with the PDF, then polled;
    # box citations and per-value confidence scores).
    for _pipeline_name, _model in (
        ("pageindex_page_extract_2", "page-extract-2"),
        ("pageindex_page_extract_2_pro", "page-extract-2-pro"),
    ):
        register_fn(
            _pipeline_spec(
                pipeline_name=_pipeline_name,
                provider_name="pageindex",
                config={
                    "model": _model,
                    "cite_sources": "box",
                    "confidence_scores": True,
                },
            )
        )

    # PageIndex Page Extract 1 (REST API: a job started with the PDF, then polled), one pipeline per tier.
    for _tier in ("standard", "pro", "max"):
        register_fn(
            _pipeline_spec(
                pipeline_name=f"pageindex_extract_{_tier}",
                provider_name="pageindex",
                config={"tier": _tier},
            )
        )

    # Sarvam Extract (REST API: a job started with the file, then polled), one pipeline per mode.
    # price_per_page_usd is the list price per processed page (Basic Rs 1, Advanced Rs 2.50;
    # about $10 and $25 per 1,000 pages at Rs 95/USD).
    for _mode, _price in (("basic", 0.010), ("advanced", 0.025)):
        register_fn(
            _pipeline_spec(
                pipeline_name=f"sarvam_extract_{_mode}",
                provider_name="sarvam_extract",
                config={"mode": _mode, "language": "en-IN", "price_per_page_usd": _price},
            )
        )

    # Bypass Datalab's server cache: a cached result returns at once and bills
    # $0, so a rerun would report neither the real cost nor the real latency.
    for _extraction_mode in ("turbo", "fast", "balanced", "accurate"):
        register_fn(
            _pipeline_spec(
                pipeline_name=f"datalab_extract_{_extraction_mode}",
                provider_name="datalab_extract",
                config={
                    "extraction_mode": _extraction_mode,
                    "output_format": "json",
                    "skip_cache": True,
                },
            )
        )

    pulse_schema_common = {
        "model": "ultra-2",
        "extensions": {"word_level_bounding_boxes": True},
        "schema_prompt": (
            "Extract the document into the provided JSON schema. Use only information present in the document."
        ),
        "async_run": True,
    }
    for _mode, _effort in (("non_effort", False), ("effort", True)):
        register_fn(
            _pipeline_spec(
                pipeline_name=f"pulse_schema_{_mode}",
                provider_name="pulse_extract",
                config={**pulse_schema_common, "effort": _effort},
            )
        )

    # =========================================================================
    # Open-weight pipelines (self-hosted)
    # =========================================================================
    # These have no vendor API. Each reads the URL of a deployment you run
    # yourself from the env var named below (or a `server_url` config override);
    # there are no default endpoints. See .env.example.

    # lift SDK /extract deployment (LIFT_ENDPOINT_URL).
    register_fn(
        _pipeline_spec(
            pipeline_name="lift_extract",
            provider_name="lift_extract",
        )
    )

    # vLLM uses page images. The smaller 100 DPI inputs bound raster memory on
    # long scans. Keep JSON object mode because grammar compilation for large
    # schemas can stall the server. Each deployment supplies its own URL.
    for prefix, model, endpoint, dpi in (
        ("qwen3_6_35b_a3b_fp8", "qwen3.6-35b-a3b-fp8", "QWEN35_SERVER_URL", 150),
        ("gemma4_26b", "gemma-4-26b-a4b", "GEMMA4_SERVER_URL", 100),
        ("nuextract_2_8b", "nuextract-2-8b", "NUEXTRACT2_SERVER_URL", 150),
        ("internvl3_5_8b", "internvl3-5-8b", "INTERNVL35_8B_SERVER_URL", 100),
        ("internvl3_5_14b", "internvl3-5-14b", "INTERNVL35_14B_SERVER_URL", 100),
        ("minicpm_v_4_5", "minicpm-v-4-5", "MINICPM_V_SERVER_URL", 100),
        ("qwen3_5_35b_a3b_fp8", "qwen3.5-35b-a3b-fp8", "QWEN3_5_35B_SERVER_URL", 150),
        ("qwen3_5_9b", "qwen3.5-9b", "QWEN3_5_9B_SERVER_URL", 150),
        ("gemma4_e4b", "gemma-4-e4b", "GEMMA4_E4B_SERVER_URL", 100),
        ("gemma4_e2b", "gemma-4-e2b", "GEMMA4_E2B_SERVER_URL", 100),
        ("kimi_vl_a3b", "kimi-vl-a3b-instruct", "KIMI_VL_SERVER_URL", 100),
        ("glm_4_6v_flash", "glm-4.6v-flash", "GLM_4_6V_SERVER_URL", 100),
        ("qwen3_8_27b_fp8", "qwen3.8-27b-fp8", "QWEN3_8_27B_SERVER_URL", 150),
        ("qwen3_8_flash_next_fp8", "qwen3.8-flash-next-fp8", "QWEN3_8_FLASH_NEXT_SERVER_URL", 150),
        ("qwen3_5_2b", "qwen3.5-2b", "QWEN3_5_2B_SERVER_URL", 150),
        ("qwen3_5_0_8b", "qwen3.5-0.8b", "QWEN3_5_0_8B_SERVER_URL", 150),
        ("gemma4_12b", "gemma-4-12b", "GEMMA4_12B_SERVER_URL", 100),
        ("qwen3_5_4b", "qwen3.5-4b", "QWEN3_5_4B_SERVER_URL", 150),
    ):
        register_fn(
            _pipeline_spec(
                pipeline_name=f"{prefix}_vllm_extract_oneshot_structured_output_file",
                provider_name="vllm_extract",
                config={
                    "model": model,
                    "endpoint_env_var": endpoint,
                    "additional_properties_false": True,
                    "structured_output": False,
                    **({"dpi": dpi} if dpi != 150 else {}),
                },
            )
        )

    # Moonshot's file-extract returns text for a second stage. Use page images for one-shot vision.
    register_fn(
        _pipeline_spec(
            pipeline_name="kimi_k3_moonshot_extract_oneshot_structured_output_file",
            provider_name="kimi_moonshot_extract",
            config={"model": "kimi-k3", "reasoning_effort": "max", "additional_properties_false": True},
        )
    )

    # NuExtract3 extracts natively from a template rather than a JSON Schema;
    # the provider converts the schema before the call (NUEXTRACT3_SERVER_URL).
    register_fn(
        _pipeline_spec(
            pipeline_name="nuextract3_extract",
            provider_name="nuextract3_extract",
            config={
                "endpoint_env_var": "NUEXTRACT3_SERVER_URL",
            },
        )
    )

    # The provider provisions a pinned KYNEX checkout and isolated dependencies.
    register_fn(
        _pipeline_spec(
            pipeline_name="kynex_gpt_5_4",
            provider_name="kynex_extract",
        )
    )
