# Available Pipelines

Find your pipeline in `extract-bench pipelines` and install the name in its **Install extra** column.
For example, the OpenAI GPT pipelines use `openai-gpt`. The Codex pipelines use `openai-gpt-codex`.

```bash
pip install "llama-extract-bench[openai-gpt]"
# From a checkout
uv sync --extra openai-gpt
```

The same extra covers all model versions and settings for a provider.
Use `runners` for all providers. Page-image pipelines also need Poppler on your
`PATH`. Coding agents require [additional setup](#coding-agent-setup).
The table lists their base IDs. Append `_evidence` or `_evidence_confidence`
to any coding-agent ID to select [additional outputs](#coding-agents).

## Extract Pipelines (ExtractBench)

Extraction pipelines run per split over the ExtractBench dataset:

```bash
uv run extract-bench download
uv run extract-bench run <pipeline_name>
```

| Pipeline | Provider | Notes |
|---|---|---|
| `llamaextract_cost_effective` / `llamaextract_agentic` | LlamaExtract V2 API | Extract v2.6 with citations enabled (`LLAMA_CLOUD_API_KEY`) |
| `llamaextract_agentic_plus` | LlamaExtract V2 API | Extract v2.6, citations enabled |
| `llamaextract_agentic_plus_max_effort` | LlamaExtract V2 API | Agentic Plus with `effort=max`, `latest`, citations and confidence scores enabled |
| `openai_gpt_4_1_extract_oneshot_structured_output_file` / `openai_gpt_4_1_mini_extract_oneshot_structured_output_file` / `openai_gpt_4_1_nano_extract_oneshot_structured_output_file` | OpenAI Responses | structured output over the uploaded file |
| `openai_gpt_5_nano_extract_oneshot_structured_output_file` | OpenAI Responses | structured output over the uploaded file |
| `openai_gpt_5_4_extract_oneshot_structured_output_file` / `openai_gpt_5_4_mini_extract_oneshot_structured_output_file` / `openai_gpt_5_4_nano_extract_oneshot_structured_output_file` | OpenAI Responses | structured output over the uploaded file |
| `openai_gpt_5_5_extract_oneshot_structured_output_file` | OpenAI Responses | structured output over the uploaded file |
| `openai_gpt_5_6_luna_extract_oneshot_structured_output_file` / `openai_gpt_5_6_sol_extract_oneshot_structured_output_file` / `openai_gpt_5_6_terra_extract_oneshot_structured_output_file` | OpenAI Responses | structured output over the uploaded file |
| `openai_gpt_6_1_sol_extract_oneshot_structured_output_file` | OpenAI Responses | structured output over the uploaded file |
| `openai_gpt_6_astra_reasoning_low_extract_oneshot_structured_output_file` | OpenAI Responses | one-shot structured output over the uploaded file (reasoning: low) |
| `gemini_3_flash_extract_oneshot_structured_output_file` | Gemini | Flash preview, low thinking |
| `gemini_3_1_flash_lite_extract_oneshot_structured_output_file` / `gemini_3_1_pro_extract_oneshot_structured_output_file` | Gemini | Flash Lite and Pro preview IDs, default thinking |
| `gemini_3_5_flash_extract_oneshot_structured_output_file` | Gemini | one-shot structured output (thinking: low) |
| `gemini_3_6_flash_extract_oneshot_structured_output_file` | Gemini | one-shot structured output (thinking: medium) |
| `gemini_3_7_flash_extract_oneshot_structured_output_file` | Gemini | one-shot structured output (thinking: medium) |
| `gemini_3_8_flash_extract_oneshot_structured_output_file` | Gemini | one-shot structured output (thinking: low) |
| `anthropic_sonnet_4_6_extract_oneshot_structured_output_file` / `anthropic_opus_4_8_extract_oneshot_structured_output_file` | Anthropic | native PDF, structured output, 32,768 output tokens |
| `anthropic_opus_5_6_extract_oneshot_structured_output_file` / `anthropic_sonnet_5_6_extract_oneshot_structured_output_file` | Anthropic | native PDF, streamed JSON schema output, medium effort, 128,000 output tokens |
| `anthropic_haiku_4_5_extract_oneshot_structured_output_file` | Anthropic | one-shot structured output |
| `glm_5_3_flash_extract_oneshot_structured_output_file` | GLM (z.ai) | one-shot structured output over the file, json_object mode; uses `GLM_ZAI_API_KEY` |
| `glm_5_4_extract_oneshot_structured_output_file` | GLM (Z.ai) | native PDF, JSON object, [default reasoning effort](https://docs.z.ai/api-reference/llm/chat-completion) (`max`), `GLM_ZAI_API_KEY` |
| `mistral_5_flash_extract_oneshot_structured_output_file` / `mistral_5_nano_extract_oneshot_structured_output_file` | Mistral API | streamed structured output over the full PDF via [Document QnA](https://docs.mistral.ai/studio/document-processing/document-qna), with default reasoning. Requires `MISTRAL_API_KEY`. |
| `deepseek_v4_1_flash_native_pdf_extract_oneshot_structured_output_file` | DeepSeek | [File parsing](https://api-docs.deepseek.com/guides/document_parsing/) with `rich_layout_recognition`, then one streamed answer with [default thinking enabled](https://api-docs.deepseek.com/quick_start/pricing/). Requires `DEEPSEEK_API_KEY`. |
| `kimi_k3_moonshot_extract_oneshot_structured_output_file` | Kimi K3 (Moonshot) | one-shot vision (150 DPI), JSON object, max reasoning, `MOONSHOT_API_KEY` |
| `gemini_cli_extract_gemini_4_argon_medium_thinking_vision` | Gemini CLI 0.59.0 | Argon medium thinking; [setup](#coding-agent-setup) |
| `gemini_cli_extract_gemini_4_hydrogen_high_thinking_vision` | Gemini CLI 0.59.0 | Hydrogen high thinking; [setup](#coding-agent-setup) |
| `agy_extract_gemini_4_hydrogen_high_thinking_vision` | Antigravity CLI 1.5.9 | Hydrogen high thinking, same prompt as Gemini CLI; [setup](#coding-agent-setup) |
| `claude_code_extract_opus_5_6` / `claude_code_extract_sonnet_5_6` | Claude Code CLI | agentic extraction with proxy accounting, [setup](#coding-agent-setup) |
| `claude_code_extract_opus_4_8` / `claude_code_extract_opus_5_5` / `claude_code_extract_sonnet_5_5` | Claude Code CLI | agentic extraction; proxy accounting; Opus 5.5 needs CLI 2.1.280+; [setup](#coding-agent-setup) |
| `codex_code_extract_gpt_5_4_low` / `codex_code_extract_gpt_5_5_low` / `codex_code_extract_gpt_5_5_high` | Codex CLI | agentic extraction; cost estimated from token usage; [setup](#coding-agent-setup) |
| `codex_code_extract_gpt_5_6_sol_low` / `codex_code_extract_gpt_5_6_terra_low` | Codex CLI | low-effort extraction; in-container shell |
| `codex_code_extract_gpt_5_6_luna_medium` | Codex CLI | medium-effort extraction; in-container shell, no cost cap |
| `codex_code_extract_gpt_6_luna_medium` / `codex_code_extract_gpt_6_luna_high` / `codex_code_extract_gpt_6_luna_xhigh` / `codex_code_extract_gpt_6_sol_low` / `codex_code_extract_gpt_6_sol_medium` / `codex_code_extract_gpt_6_sol_high` | Codex CLI | GPT-6 Luna and Sol extraction at the effort in the name; in-container shell, no cost cap |
| `codex_code_extract_gpt_6_astra_xhigh` / `codex_code_extract_gpt_6_1_sol_{low,medium,high,xhigh}` / `codex_code_extract_gpt_6_1_terra_{low,medium}` | Codex CLI | GPT-6 Astra, GPT-6.1 Sol and GPT-6.1 Terra extraction at the effort in the name; in-container shell, no cost cap |
| `codex_code_extract_gpt_6_luna_{low,medium,high,xhigh}_prompt_opt` | Codex CLI | GPT-6 Luna extraction plus a short prompt addendum: always write the output files, the documents are authorized for extraction, no field needs web access |
| `pi_extract_hy4_vision` | pi 0.84.1 | Tencent Hy4 on TokenHub, reasoning high, vision; uses `TENCENT_TOKENHUB_API_KEY`; [setup](#coding-agent-setup) |
| `muse_code_extract_ember_1_0_high` | Muse Code 1.4.14 | Meta Muse Ember 1.0, high reasoning; uses `META_API_KEY`; [setup](#coding-agent-setup) |
| `muse_code_extract_ember_1_1_{high,xhigh,max}` | Muse Code 1.4.28 | Meta Muse Ember 1.1, high / xhigh / max reasoning; uses `META_API_KEY`; [setup](#coding-agent-setup) |
| `codebuddy_extract_hy4` | CodeBuddy Code | Tencent Hy4 on TokenHub, vision; uses `TENCENT_TOKENHUB_API_KEY`; [setup](#coding-agent-setup) |
| `codebuddy_extract_hy4_flash` | CodeBuddy Code 2.191.1 (v1.2) | Tencent Hy4 Flash on TokenHub, vision; uses `TENCENT_TOKENHUB_API_KEY`; [setup](#coding-agent-setup) |
| `reducto_extract` / `reducto_deep_extract` | Reducto | Standard / Deep Extract, with citations and numerical confidence |
| `extend_extract` | Extend Performance + Review Agent | latest stable model, Review Agent scores, line/property citations; async API 2026-02-09 |
| `extend_extract_max` | Extend Max Context + Review Agent | same settings as Performance, with `large_array_max_context` |
| `extend_extract_operator` | Extend | Operator extraction (`baseVersion: 0.2.0`, `parse_performance` `2.5.0`) on the 2026-02-09 API with word-level citations and native review confidence scores; cost from the run's reported usage (`EXTEND_API_KEY`) |
| `sarvam_extract_basic` / `sarvam_extract_advanced` | Sarvam Extract | Document AI Extract API (`/doc-ai/v1/job/extract`), job-poll; Basic reads page by page, Advanced adds a whole-document pass; page citations with boxes and confidence; flat per-page price (`SARVAM_API_KEY`) |
| `pageindex_page_extract_2` | PageIndex Page Extract 2 | `page-extract-2` model; the PDF sent with its extraction job; page/box citations and confidence scores; cost from the job's reported usage (`PAGEINDEX_API_KEY`) |
| `pageindex_page_extract_2_pro` | PageIndex Page Extract 2 Pro | `page-extract-2-pro` model; the PDF sent with its extraction job; page/box citations and confidence scores; cost from the job's reported usage (`PAGEINDEX_API_KEY`) |
| `pageindex_extract_standard` / `pageindex_extract_pro` / `pageindex_extract_max` | PageIndex Page Extract 1 | Standard, Pro or Max tier; the PDF sent with its extraction job; page citations; cost from the job's reported usage (`PAGEINDEX_API_KEY`) |
| `landingai_ade_v2_extract` | LandingAI ADE v2 | DPT-3 Pro parse (`dpt-3-pro-20261111`) and v2 extract (`extract-20261111`) as async jobs at the standard tier; word-level citations from extraction ranges (atomic grounding) (`LANDING_AI_API_KEY`) |
| `parseur_extract_v3_vision` | Parseur | AI Vision engine v3; no citations (`PARSEUR_API_KEY`) |
| `parseur_extract_v4` | Parseur | AI engine v4, with citations enabled (FieldLocations) (`PARSEUR_API_KEY`) |
| `datalab_extract_turbo` | Datalab Turbo | Image-only extraction; no parsing, citations, or confidence scores |
| `datalab_extract_fast` | Datalab Lumen Extract Flash | Fast mode with source citations and inline per-field confidence from 0 to 1 |
| `datalab_extract_balanced` | Datalab Lumen Extract | Balanced mode with source citations and inline per-field confidence from 0 to 1 |
| `datalab_extract_accurate` | Datalab Lumen Extract | Accurate mode with source citations and inline per-field confidence from 0 to 1 |
| `pulse_schema_non_effort` / `pulse_schema_effort` | Pulse | Pulse API v2: `/parse` with Ultra 2 and word boxes, then `/extract` with effort low/high (`PULSE_API_KEY`) |
| `lift_extract` | Self-hosted lift SDK | requires `LIFT_ENDPOINT_URL` |
| `qwen3_6_35b_a3b_fp8_vllm_extract_oneshot_structured_output_file` | Self-hosted vLLM | Qwen3.6-35B-A3B-FP8, json_object mode; requires `QWEN35_SERVER_URL` |
| `gemma4_26b_vllm_extract_oneshot_structured_output_file` | Self-hosted vLLM | Gemma-4-26B-A4B, json_object mode; requires `GEMMA4_SERVER_URL` |
| `nuextract_2_8b_vllm_extract_oneshot_structured_output_file` | Self-hosted vLLM | NuExtract-2.0-8B, json_object mode; requires `NUEXTRACT2_SERVER_URL` |
| `internvl3_5_8b_vllm_extract_oneshot_structured_output_file` | Self-hosted vLLM | InternVL3.5-8B, json_object mode; requires `INTERNVL35_8B_SERVER_URL` |
| `internvl3_5_14b_vllm_extract_oneshot_structured_output_file` | Self-hosted vLLM | InternVL3.5-14B, json_object mode; requires `INTERNVL35_14B_SERVER_URL` |
| `minicpm_v_4_5_vllm_extract_oneshot_structured_output_file` | Self-hosted vLLM | MiniCPM-V-4.5, json_object mode; requires `MINICPM_V_SERVER_URL` |
| `qwen3_5_35b_a3b_fp8_vllm_extract_oneshot_structured_output_file` | Self-hosted vLLM | Qwen3.5-35B-A3B-FP8, json_object mode; requires `QWEN3_5_35B_SERVER_URL` |
| `qwen3_5_9b_vllm_extract_oneshot_structured_output_file` | Self-hosted vLLM | Qwen3.5-9B, json_object mode; requires `QWEN3_5_9B_SERVER_URL` |
| `gemma4_e4b_vllm_extract_oneshot_structured_output_file` | Self-hosted vLLM | Gemma-4-E4B, json_object mode; requires `GEMMA4_E4B_SERVER_URL` |
| `gemma4_e2b_vllm_extract_oneshot_structured_output_file` | Self-hosted vLLM | Gemma-4-E2B, json_object mode; requires `GEMMA4_E2B_SERVER_URL` |
| `kimi_vl_a3b_vllm_extract_oneshot_structured_output_file` | Self-hosted vLLM | Kimi-VL-A3B-Instruct, json_object mode; requires `KIMI_VL_SERVER_URL` |
| `glm_4_6v_flash_vllm_extract_oneshot_structured_output_file` | Self-hosted vLLM | GLM-4.6V-Flash, json_object mode; requires `GLM_4_6V_SERVER_URL` |
| `qwen3_8_27b_fp8_vllm_extract_oneshot_structured_output_file` | Self-hosted vLLM | Qwen3.8-27B-FP8, json_object mode; requires `QWEN3_8_27B_SERVER_URL` |
| `qwen3_8_flash_next_fp8_vllm_extract_oneshot_structured_output_file` | Self-hosted vLLM | Qwen3.8-Flash-Next-FP8, json_object mode; requires `QWEN3_8_FLASH_NEXT_SERVER_URL` |
| `qwen3_5_2b_vllm_extract_oneshot_structured_output_file` | Self-hosted vLLM | Qwen3.5-2B, json_object mode; requires `QWEN3_5_2B_SERVER_URL` |
| `qwen3_5_0_8b_vllm_extract_oneshot_structured_output_file` | Self-hosted vLLM | Qwen3.5-0.8B, json_object mode; requires `QWEN3_5_0_8B_SERVER_URL` |
| `gemma4_12b_vllm_extract_oneshot_structured_output_file` | Self-hosted vLLM | Gemma-4-12B, json_object mode; requires `GEMMA4_12B_SERVER_URL` |
| `qwen3_5_4b_vllm_extract_oneshot_structured_output_file` | Self-hosted vLLM | Qwen3.5-4B, json_object mode; requires `QWEN3_5_4B_SERVER_URL` |
| `nuextract3_extract` | Self-hosted vLLM | schema converted to a NuExtract template; requires `NUEXTRACT3_SERVER_URL` |

### Coding Agents

Each coding-agent ID starts with `<harness>_extract_<model>`, as in
`claude_code_extract_sonnet_5_6`. Some IDs also include settings such as
reasoning effort, vision or a prompt variant. Use the full base ID from the
table above, including those settings, then append the output suffix last.

All three variants write the same extraction schema to `output.json`. The
evidence variants write additional fields to `citations.json` as a JSON array.

| Output suffix | Example pipeline ID | Additional output |
| --- | --- | --- |
| None | `codex_code_extract_gpt_6_luna_medium_prompt_opt` | None |
| `_evidence` | `codex_code_extract_gpt_6_luna_medium_prompt_opt_evidence` | Page and bounding box |
| `_evidence_confidence` | `codex_code_extract_gpt_6_luna_medium_prompt_opt_evidence_confidence` | Page and bounding box, plus confidence for every returned value, including explicit nulls |

### Direct model API conventions

For a new direct model pipeline, use the provider's documented PDF input for that model and endpoint.
Submit the complete PDF inline or upload it and reference the file in the model request. Prefer a mode
that retains figures and layout. Include upload, provider-side parsing and inference in the document
deadline, latency and cost. Record known parsing charges even if generation fails.

If the deployment has no supported PDF input, render pages for a vision model. Record the rendering
resolution. A separate service that returns text for the client to insert in a prompt is a two-stage
pipeline. Give changed input representations distinct pipeline names and keep published routes reproducible.
Never switch representations silently after a rejection.

DeepSeek Flash's native PDF route uses the [Files API](https://api-docs.deepseek.com/guides/files_api/)
for up to 1,000 pages and 100 MiB. It sends the returned file ID to Chat Completions and requests deletion
afterward. [Parsing](https://api-docs.deepseek.com/quick_start/pricing/) costs $0.225 per 1,000 pages
in addition to token charges. The model alias `deepseek-flash` can change over time.

Use a versioned model ID when the API exposes one. Record the serving endpoint, reasoning settings,
input representation, and pricing basis so a result can be reproduced. Use the provider's available output
window. Leave the token cap unset when the server uses the available window, or request its documented
maximum when the default is lower.

Stream OpenAI-compatible Chat Completions via the shared `read_chat_stream` helper. Request terminal
usage where the API requires it. Keep answer text and reasoning separate, and preserve the finish reason,
partial answer, and reported usage on stream interruption. Record the bill before validating the answer.
Missing usage leaves cost unknown.

For GLM-5.3 Flash and GLM-5.4, the runner saves each streamed answer in `traces/model_responses/`
before JSON recovery. Each `*.response.json` contains the example ID and the assembled completion,
including reasoning when returned. Its `*.response.wire.jsonl.gz` companion contains the original
stream chunks with timestamps and the example ID, including when generation times out. Keep both private
when they contain document data.

Direct model pipelines try the full configured input first. The first answer is final, even at a token limit. Local JSON repair can close an unfinished string using only the characters returned. It drops an unterminated numeric literal because missing digits can change its magnitude. The scorer compares recovered values against the full reference.

After a size rejection, adapters use any reported output headroom before reducing the input. Depending on the input format they can compact or prune very large schemas, downscale images, or drop trailing pages. NuExtract3 drops trailing pages to fit image or context limits. The raw result records input reductions.

The runner controls transient retries, including rate limits. All attempts share the document deadline.

## Two-stage extraction

Use `TwoStageExtractProvider` directly in Python. The parser returns one Markdown string per
page, including blank pages. The extractor receives the joined Markdown with one-based
`<!-- Page N -->` markers and the request's JSON Schema. This offline example reads a
two-page text file and uses a local rule in place of an LLM.

```python
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

from extract_bench.inference.providers.extract.two_stage import (
    Extraction,
    ParsedDocument,
    TwoStageExtractProvider,
)
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest
from extract_bench.schemas.product import ProductType


def parse(path: Path) -> ParsedDocument:
    pages = path.read_text(encoding="utf-8").split("\f")
    return ParsedDocument(pages, cost_usd=0.0)


def extract(text: str, schema: Mapping[str, object]) -> Extraction:
    fields = dict(line.split("=", 1) for line in text.splitlines() if "=" in line)
    properties = schema["properties"]
    assert isinstance(properties, Mapping)
    return Extraction({key: fields.get(key) for key in properties}, cost_usd=0.0)


provider = TwoStageExtractProvider(parse, extract)
pipeline = PipelineSpec(
    pipeline_name="text_form_v1",
    provider_name=provider.provider_name,
    product_type=ProductType.EXTRACT,
)
with TemporaryDirectory() as directory:
    path = Path(directory) / "form.txt"
    path.write_text("Invoice\fnumber=INV-42", encoding="utf-8")
    request = InferenceRequest(
        example_id="form",
        source_file_path=str(path),
        product_type=ProductType.EXTRACT,
        schema_override={"type": "object", "properties": {"number": {"type": "string"}}},
    )
    result = provider.run_inference_normalized(pipeline, request)
    print(result.output.extracted_data)  # {'number': 'INV-42'}
```

For a benchmark run, pass the provider and pipeline to `InferenceRunner`. Give each parser
and model combination a distinct pipeline name. The callbacks handle input limits, SDK
timeouts and retries. Return any `field_citations` with the extraction.

Each callback returns its total cost in USD, including retries. Use a finite nonnegative
amount, `0.0` for free or `None` for unknown. Only `TwoStageExtractProvider` reports
charges to the runner. It rejects callbacks that emit billing events or attach bills to
exceptions. If the extractor raises before returning, the runner retains the parse charge
and marks the bill incomplete. If the extractor returns after cancellation, the runner
retains both charges and discards the prediction.

## Setup

Copy `.env.example` to `.env` and fill in the API keys / endpoints for the providers you want to use:

```bash
cp .env.example .env
```

### Oversized PDF preflight

DeepSeek native PDF uses lossless compression above 100 MiB. Mistral and Gemini do so above 50 MB. First-party OpenAI Responses
does so at 50 MB or above. An explicit byte-size rejection on the original PDF can trigger one
compression retry, including on OpenAI-compatible gateways. Compression counts toward
extraction latency. [Mistral limits](https://docs.mistral.ai/resources/known-limitations) · [OpenAI file inputs](https://developers.openai.com/api/docs/guides/file-inputs#usage-considerations) · [Gemini PDF limits](https://ai.google.dev/gemini-api/docs/document-processing)

The runner needs libjpeg-turbo's `jpegtran` only when it must shrink embedded JPEGs to meet the byte
limit. It records the original and compressed file hashes and sizes, page count, tool versions, and
preparation time under `pdf_preflight`.

### Coding-agent setup

All nine coding-agent providers require Docker and an exact `--harness_version`.
The [runner](isolated-agents.md) builds the common image and installs the CLI
separately. Set the API key on the controller.

| Harness | CLI package or Linux executable | Controller key |
| --- | --- | --- |
| Claude Code | `@anthropic-ai/claude-code` | `ANTHROPIC_API_KEY` or `ANTHROPIC_NON_ZDR_API_KEY` for non-ZDR pipelines |
| Codex CLI | `@openai/codex` | `CODEX_API_KEY` |
| Codex with DeepSeek or GLM | `@openai/codex` | `DEEPSEEK_API_KEY` or `GLM_API_KEY` for the configured endpoint |
| Gemini CLI | `@google/gemini-cli` | `GEMINI_API_KEY` |
| Antigravity CLI | `agy` | `GEMINI_API_KEY` |
| pi | `@earendil-works/pi-coding-agent` | `TENCENT_TOKENHUB_API_KEY` |
| CodeBuddy Code | `@tencent-ai/codebuddy-code` | `TENCENT_TOKENHUB_API_KEY` |
| Muse Code | `muse` | `META_API_KEY` |

For both direct and Claude Code pipelines, use an `ANTHROPIC_API_KEY` eligible for [Opus 5.6 data retention requirements](https://platform.claude.com/docs/en/models/opus-5-6/overview) when running Opus 5.6.

Use Claude Code 2.1.280 or newer for Opus 5.5. To run Pro, add `--dataset pro`.
For one document, pass `--file /path/to/document.pdf` with the matching
`document.test.json` beside it. KYNEX uses its own pinned integration.
