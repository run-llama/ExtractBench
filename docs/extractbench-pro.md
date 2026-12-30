# ExtractBench Pro

Details specific to ExtractBench Pro. Installation, download, usage, metrics and configuration shared with ExtractBench are in the [README](../README.md).

- **Dataset:** [`llamaindex/ExtractBenchPro`](https://huggingface.co/datasets/llamaindex/ExtractBenchPro)
- **Website:** [extractbench.ai/pro](https://www.extractbench.ai/pro/)
- **Launch post:** [Introducing ExtractBench Pro](https://www.llamaindex.ai/blog/introducing-extractbench-pro)
- **Leaderboard:** [README](../README.md#extractbench-pro-leaderboard), full table with per-challenge rows in [leaderboard-pro.csv](../leaderboard-pro.csv)

## Overview

ExtractBench Pro is the hard companion to ExtractBench. The task is the same: given a full document and a user-written schema, return a schema-valid JSON object with the correct, exhaustive values and evidence for each one. The difference is what makes a value hard. In Pro, many values cannot be copied from the page. They have to be read off a chart or a drawing, counted under the document's own rules, or decoded with its own vocabulary.

Pro contains **100 documents (2,622 pages, 1–83 pages each)** across 86 document types, with 144,141 expected values. The documents are derived from real long-tail documents and grouped into six challenges.

## Challenges

Each document belongs to exactly one challenge: the one a naive reader most often gets wrong in it. A document can also contain values of other challenges, and values that are read directly from the page.

| Challenge (`--group`) | What it tests | Documents | Pages | Expected values |
|---|---|---:|---:|---:|
| `interpretation_rules` | Document instructions govern records, versions, scopes, codes and units | 22 | 875 | 121,287 |
| `custom_terminology` | Definitions in the document determine the meanings of terms and categories | 14 | 606 | 15,242 |
| `conditional_aggregation` | Conditions determine which records contribute to counts and sums | 12 | 225 | 409 |
| `relational_diagrams` | All or part of the value depends on a line in a diagram rather than a printed value | 20 | 352 | 2,349 |
| `charts_and_maps` | Read charts, maps and other graphics alongside the document’s instructions | 25 | 557 | 1,347 |
| `long_single_pages` | Hundreds of values on one extremely long, narrow chart sheet, such as a well log or a time-location chart | 7 | 7 | 3,507 |
| **Total** | | **100** | **2,622** | **144,141** |

The document types in each challenge are listed on the [dataset card](https://huggingface.co/datasets/llamaindex/ExtractBenchPro#challenge-subsets).

## Capture, length, and domain

Each document is also tagged by how most of its pages were captured, by length, and by business domain. These axes are independent of the challenge.

| Perception | Documents | What most pages look like |
|---|---:|---|
| `digital` | 25 | Born-digital pages with a text layer |
| `image` | 8 | Clean page images without scanner noise |
| `scan` | 44 | Light or medium scan |
| `heavy_scan` | 16 | Heavy or extreme scan |
| `handwritten` | 7 | Hand-filled forms or handwritten values |

- **Length:** `short` (10 pages or fewer) 8 documents, `medium` (11–50 pages) 81 documents, `long` (more than 50 pages) 11 documents.
- **Domain:** D1 finance (27), D2 energy (19), D3 government (16), D5 supply chain (9), D6 healthcare (13), D7 legal (3), D8 real estate (13), using the [ExtractBench domain codes](extractbench.md#tag-axes).

Seven of the eight short documents are single plotter sheets 13 to 17 feet long (well logs, a borehole core log, a track chart, and time-location charts), scanned or photocopied, with no text layer; each asks for 390 to 715 values. Charts, maps and drawings in other documents are often page images too, so their values cannot be read from a text layer. Some scanned documents carry a text layer that does not match the printed page; the printed page is authoritative.

## Sources and ground truth

Every document is synthetic: its values are fictional and fixed before the page is rendered, so the expected output is exact by construction. Each value's scoring rule lists its accepted readings with their source locations (`page`, `bbox`, `quote`, `value`), and any accepted reading counts as correct.

Grounding F1 (box level) and page-level grounding F1 are computed on the 81 documents with verified ground-truth evidence. Value F1 and % Perfect use all 100 documents.

The Pro CSV and evaluation reports use two scoring windows. The website calls `@30m` **30-minute limit** and `@3h` **No time limit**. The three-hour window matches the execution deadline. In evaluation reports, unsuffixed metrics alias `@30m`.

Both windows use the same runs and document denominators. Outputs completed exactly at the cutoff count. Failed extractions and outputs that arrive after the cutoff score zero for extraction and grounding. Costs and measured latency are shared across windows.

## Local layout

`extract-bench download --dataset pro` writes one directory per challenge under `data-pro/`, with a `<stem>.pdf` and `<stem>.test.json` for each document. Results go to `output-pro/<pipeline_name>/<challenge>/`. Both are kept separate from the original ExtractBench `data/` and `output/`.

Pro has no `--test` subset. To try a pipeline on a smaller slice, run a single challenge with `--group`; `long_single_pages` is the smallest by page count (7 documents, 7 pages).

`download --dataset pro` updates existing downloads to the current names. `run --dataset pro` also updates cached prediction paths and IDs before inference, preserving PDF and prediction content. Conflicting paths or malformed legacy metadata stop the repair. Original `--group` names remain accepted.

## Leaderboard pipelines

| Pipeline name | Leaderboard name |
|---------------|------------------|
| `claude_code_extract_opus_5_5_evidence` | Claude Code Opus 5.5 |
| `claude_code_extract_sonnet_5_5_evidence` | Claude Code Sonnet 5.5 |
| `codebuddy_extract_hy4_evidence` | CodeBuddy Code (Tencent Hy4) |
| `codebuddy_extract_hy4_flash_evidence` | CodeBuddy Code (Tencent Hy4 Flash) |
| `codex_code_extract_gpt_6_1_sol_low_evidence` | Codex GPT-6.1 Sol |
| `codex_code_extract_gpt_6_astra_xhigh_evidence` | Codex GPT-6 Astra |
| `codex_code_extract_gpt_6_luna_medium_prompt_opt_evidence` | Codex GPT-6 Luna |
| `datalab_extract_accurate` | Datalab Accurate |
| `datalab_extract_balanced` | Datalab Balanced |
| `datalab_extract_fast` | Datalab Fast |
| `extend_extract_operator` | Extend Operator |
| `gemini_cli_extract_gemini_4_argon_medium_thinking_vision_evidence` | Gemini CLI (Gemini 4 Argon Medium) |
| `gemini_cli_extract_gemini_4_hydrogen_high_thinking_vision_evidence` | Gemini CLI (Gemini 4 Hydrogen) |
| `llamaextract_agentic` | LlamaExtract Agentic |
| `llamaextract_agentic_plus` | LlamaExtract Agentic Plus |
| `llamaextract_agentic_plus_max_effort` | LlamaExtract Agentic Plus (Max Effort) |
| `llamaextract_cost_effective` | LlamaExtract Cost Effective |
| `pageindex_page_extract_2_pro` | PageIndex Page Extract 2 Pro |
| `pulse_schema_effort` | Pulse Effort |
| `reducto_deep_extract` | Reducto Deep |

See [pipelines.md](pipelines.md) for registered configurations.

## Cost of a full run

Costs use each provider's official list price. For 2,622 pages, [Datalab’s extraction rates](https://www.datalab.to/pricing) are $2, $7.50 and $15 per 1,000 pages for Fast, Balanced and Accurate, respectively. The totals exclude discounts and unreported usage.

| Category | One full run | Examples |
|---|---:|---|
| LlamaExtract | $26 – $301 | Cost Effective ~$26, Agentic ~$82, Agentic Plus ~$197, Agentic Plus (Max Effort) ~$301 |
| Specialized APIs | $5 – $315 | Datalab Fast ~$5, Datalab Balanced ~$20, Datalab Accurate ~$39, Reducto Deep ~$157, Extend Operator ~$202, PageIndex Page Extract 2 Pro ~$262 ($315 with boxes), Pulse Effort ~$265 |
| Coding agents | $8 – $471 | CodeBuddy Code (Hy4 Flash) ~$8, Codex GPT-6.1 Sol ~$60, Claude Code Sonnet 5.5 ~$114, Claude Code Opus 5.5 ~$247, Codex GPT-6 Astra ~$471 |

The leaderboard reports the unweighted mean of each document's cost divided by its page count, pooling documents across challenges for the overall mean. Per-system rates are in [leaderboard-pro.csv](../leaderboard-pro.csv) (`Cost_Per_Page`, in dollars per page). The optional `Grounding_Added_Cost_Per_Page` and `Confidence_Added_Cost_Per_Page` columns use the [same cost conventions as ExtractBench](extractbench.md#optional-feature-costs).

## Submitting results

Generate the seven rows for one pipeline from its saved predictions. The script reads a local runner directory or a downloaded submission and makes no inference requests.

```bash
uv run extract-bench download --dataset pro --revision=fdf734a4d241a011bb262948b90cd7fbdf9d9ed7
uv run scripts/leaderboard_pro.py results/mistral_5_flash_extract
uv run scripts/leaderboard_pro.py output-pro/my_pipeline --provider "My model" --category "Coding Agents" --header
```

Use `--check` to compare all seven rows exactly, including both windows. The [shared options](extractbench.md#submitting-results) control metadata, ranking and fees. Every document requires a prediction or failure receipt. For a legacy archive with missing receipts, `--missing-as-failures` explicitly assigns zero credit to absent documents. For these archives, average cost over recorded attempts. Leave cost blank if any recorded attempt has incomplete billing. Latency requires timing for every document in the group.

Add seven rows per system to [leaderboard-pro.csv](../leaderboard-pro.csv): the overall row (`Challenge` = `all`) and one row for each of the six challenges. Each row carries `Pipeline`, `Reasoning`, `include_in_rankings` (`true` or `false`, consistent across all seven rows), `Documents`, `Grounding_Documents`, `Cost_Per_Page`, and both score views:

| Metric | 30-minute limit | No time limit |
|---|---|---|
| % Perfect | `Perfect_Documents@30m` | `Perfect_Documents@3h` |
| Value F1 | `Value_F1@30m` | `Value_F1@3h` |
| Value precision | `Value_Precision@30m` | `Value_Precision@3h` |
| Value recall | `Value_Recall@30m` | `Value_Recall@3h` |
| Grounding F1 | `Word_Grounding@30m` | `Word_Grounding@3h` |
| Page-level grounding F1 | `Page_Grounding@30m` | `Page_Grounding@3h` |
| Confidence coverage | `Confidence_Coverage@30m` | `Confidence_Coverage@3h` |
| Confidence AUGRC | `Confidence_AUGRC@30m` | `Confidence_AUGRC@3h` |

Report mean wall-clock seconds per document in `Latency_S_Per_Doc` for each challenge and `all`. Use the [shared ExtractBench latency convention](../README.md#leaderboards).

All scores in the table are percentages except AUGRC, which is a raw fraction. Compute [confidence metrics](extractbench.md#confidence-metrics) separately for each row and time limit. Pool cells only from outputs completed within the corresponding window. Leave unreported or undefined metrics blank.

Follow the shared steps in [Submitting results](../README.md#submitting-results).

Inference runs use a three-hour execution limit per document. Job-status polling defaults to three seconds, with backoff for rate limits and transient errors.
