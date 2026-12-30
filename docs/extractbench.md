# ExtractBench

Details specific to the original ExtractBench benchmark. Installation, download, usage, metrics and configuration shared with ExtractBench Pro are in the [README](../README.md).

- **Dataset:** [`llamaindex/ExtractBench`](https://huggingface.co/datasets/llamaindex/ExtractBench)
- **Paper:** [arXiv 2607.29677](https://arxiv.org/abs/2607.29677)
- **Launch post:** [Introducing ExtractBench](https://www.llamaindex.ai/blog/introducing-extractbench)
- **Leaderboard:** [README](../README.md#extractbench-leaderboard), full table in [leaderboard.csv](../leaderboard.csv)
- **Leaderboard annotations:** [ExtractBench v1.2](https://huggingface.co/datasets/llamaindex/ExtractBench/tree/d56cdd69b8baa247d18b6db592309cdb7e3dadfd), scored with [scorer revision 09a83a2](https://github.com/run-llama/ExtractBench/commit/09a83a2f010123c9f4b34d89520a625f2c1b8308).

## Overview

The benchmark covers **370 documents (4,869 pages)** across 8 business domains and 67 document types, each type with its own schema. Every document is tagged along five independent axes: task challenge, perception challenge, table structure, length, and business domain, so a low score can be traced to its cause.

## Splits

The benchmark is split by document length, with one JSONL row per (document, schema) test case plus the source PDFs:

| Split | File | Documents | Pages | Length |
|-------|------|----------:|------:|--------|
| **Short** | `short.jsonl` | 252 | 615 | ≤10 pages |
| **Medium** | `medium.jsonl` | 98 | 2,438 | 11–50 pages |
| **Long** | `long.jsonl` | 20 | 1,816 | >50 pages |
| **Total** | | **370** | **4,869** | |

Run one split with `--group short`, `--group medium`, or `--group long`. The `--test` subset has 6 documents: 3 short, 2 medium, and 1 long.

## Domains

The benchmark spans 8 business domains and 67 document types: finance and fund holdings, energy-sector regulatory forms, government procurement and customs, auto valuation, supply chain, healthcare remittance, legal and bankruptcy filings, and real estate.

## Tag axes

**What each task challenge tests:**

- **T1: long-list completeness.** Recover *every* record of a repeated structure that can span many pages. Typical failures are truncation, duplicated or merged rows, hallucinated records, and values attached to the wrong record.
- **T2: needle-in-haystack.** Find a small number of requested facts in a long document. T2 has few target records but many plausible mentions, only one of which is canonical; failures are missed targets, wrong occurrences, and unnormalized paraphrases.
- **T3: dense documents.** Fill many fields from a document dense with labels, blanks, checkboxes, handwriting, and scan artifacts. The characteristic failure is over-extraction, inventing a value for a field that is actually blank, compounded by missed checkboxes and mislabeled fields.

A document can carry more than one task challenge.

The other axes are tagged independently of the task challenge:

- **Table structure** — S1 merged headers, S2 header not at top / pivoted, S3 cross-page table, S4 enormous table, S5 table within a cell.
- **Perception challenge** — P1 rotated or image-only capture, P2 scanned page images, and P3 handwriting. 38 documents are degraded re-captures of documents that also appear clean, so capture degradation is a paired measurement on the same documents.
- **Business domain** — D1 finance (145), D2 energy (98), D3 government (49), D4 automotive (27), D5 supply chain (20), D6 healthcare (15), D7 legal (10), D8 real estate (6).

## Sources

All documents come from public records: SEC and regulatory filings, government procurement and customs forms, court and agency exhibits (including tax forms such as W-2, 1040, K-1, and 1099-B), Texas Railroad Commission energy filings, and published business documents. 325 are real; 45 are synthetic long lists rendered from real layouts. PDF metadata has been stripped from every file.

## Ground truth

Ground truth uses a method matched to each source: adjudicated agreement across independent extraction systems for real documents, values fixed before rendering for synthetic long lists, and human-verified values and boxes for forms. A field can have alternate accepted readings and one or more annotated source locations. Value F1 accepts the reference value or an accepted alternative. Grounding checks the location associated with the matched reading or shared across readings.

### Grounding coverage

All 370 v1.2 documents have at least one field with a source box and page (252 Short, 98 Medium, 20 Long). Coverage within a document varies. For example, a field annotated with just a page contributes to page-level grounding F1 only. Omitting all citations on an eligible document earns zero grounding credit.

All submissions use the same 370-document denominator for Value F1 and both grounding metrics. Each document has equal weight within its split and overall. On Oklahoma, the default scorer completes the large owner array using exact sparse matching. Parseur v3 Vision scored 67.84% Value F1 and 0% on both grounding metrics because the submission supplied no citations.

## Leaderboard pipelines

The table lists the current CLI names for the 14 paper baselines. For archived
predictions, use the exact `Pipeline` ID in [leaderboard.csv](../leaderboard.csv).
The 18 vLLM submissions use the current short IDs. Their published runs capped
output at 32,768 tokens (65,536 for GLM-4.6V Flash). The current pipelines use
the server's available output budget, so reruns can produce longer answers.

The [archived DeepSeek V4.1 Flash and Kimi K3 results](https://huggingface.co/datasets/llamaindex/ExtractBench-results/tree/829e48c66b27377e94f1caa6917c396f8f068ecc/results)
were removed from the leaderboard because the current pipelines cannot reproduce
those runs. DeepSeek used page images with thinking off. The current pipeline
sends PDFs with thinking on. Kimi ran on Fireworks and now uses Moonshot.

Gemini 3.5 Flash remains in the CSV as `gemini_3_5_flash_extract`, excluded from
[rankings](https://github.com/run-llama/ExtractBench/pull/243). Seven answers
hit an artificial output limit, and the original checkpoint is unavailable.

| Pipeline name | Name in paper |
|---------------|---------------|
| `llamaextract_agentic_plus` | LlamaExtract Agentic Plus |
| `llamaextract_agentic` | LlamaExtract Agentic |
| `llamaextract_cost_effective` | LlamaExtract Cost-Effective |
| `reducto_deep_extract` | Reducto Deep Extract |
| `extend_extract_max` | Extend (Max Context) |
| `datalab_extract_balanced` | Datalab Balanced |
| `codex_code_extract_gpt_5_5_low` | Codex (GPT-5.5) |
| `claude_code_extract_opus_4_8` | Claude Code (Opus 4.8) |
| `qwen3_6_35b_a3b_fp8_vllm_extract` | Qwen3.6 35B (self-hosted) |
| `gemma4_26b_vllm_extract` | Gemma4 26B (self-hosted) |
| `nuextract3_extract` | NuExtract3 (self-hosted) |
| `lift_extract` | Lift Datalab 9B (self-hosted) |
| `gemini_3_5_flash_extract` | Google Gemini 3.5 Flash |
| `openai_gpt_5_4_nano_extract` | OpenAI GPT-5.4 Nano |

The four self-hosted pipelines need an endpoint you run yourself; see [.env.example](../.env.example). Other configurations of the same systems are registered too (`reducto_extract`, `extend_extract`, `codex_code_extract_gpt_5_5_high`, and more). Run `uv run extract-bench pipelines` for the full roster, or see [pipelines.md](pipelines.md).

The three LlamaExtract leaderboard pipelines select Extract v2.6 with citations enabled and no custom Parse configuration. All three return word-level citation boxes.

## Cost of a full run

Costs use each provider's official listed price. A run's total cost is the sum of its recorded per-document costs; unreported usage leaves that total incomplete. Self-hosted models also incur GPU costs.

The leaderboard reports the unweighted mean of each document's cost divided by its page count, overall and within each split. The overall mean pools documents across splits. Use the evaluation reports' recorded totals when budgeting a full run. Per-system rates are in [leaderboard.csv](../leaderboard.csv) (`Cost_Per_Page`, `Cost_Short`, `Cost_Medium`, `Cost_Long`, in dollars per page).

### Optional feature costs

Both leaderboard CSVs separate base `Cost_Per_Page` from `Grounding_Added_Cost_Per_Page` and `Confidence_Added_Cost_Per_Page`, all in USD/page. Zero means included; blank means unavailable or unpriced; a positive value is the additional charge. For example, Extend includes grounding and adds $0.01/page for Review Agent confidence.

## Results layout

```
output/<pipeline_name>/
├── short/      # one directory per split
├── medium/
└── long/
```

See "Output Structure" under [Configuration](../README.md#configuration) for the files in each split directory.

## Submitting results

Add one row per system to [leaderboard.csv](../leaderboard.csv). Each row carries `Pipeline`, `Reasoning`, `include_in_rankings` (`true` or `false`), value F1 (`Overall`, `Short`, `Medium`, `Long`), precision and recall per split (`P_*`, `R_*`), word- and page-level grounding F1 overall and per split, cost per page overall and per split, and latency per document per split. Then follow the shared steps in [Submitting results](../README.md#submitting-results).

Inference runs use a three-hour execution limit per document. Job-status polling defaults to three seconds, with backoff for rate limits and transient errors.

### Confidence metrics

Pool Value F1 cells across the documents in each leaderboard row separately for `@30m` and `@3h`. Unsuffixed confidence metrics alias `@30m`. Leave unreported or undefined metrics blank.

- **`Confidence_Coverage`** is the percentage of returned cells with a confidence score, including explicit zeros.
- **`Confidence_AUGRC`** ranks returned cells by descending confidence. Fields the provider leaves out are not ranked. Missing scores tie with zero. For $N$ ranked cells and $E_k$ errors among the first $k$, raw AUGRC is $\sum_{k=1}^{N} E_k/N^2$, averaged over orderings within ties. Lower is better.
- **`Confidence_AUGRC_Short`**, **`Confidence_AUGRC_Medium`**, and **`Confidence_AUGRC_Long`** use the same pooling and cutoff within their respective document lengths.

For scalar arrays, use the array score or, if absent, the lowest available element score. Duplicate scores at a path use the highest. A cell without a score inherits its nearest scored object ancestor.

The [acceptance curves](../confidence-curves.csv) show correctly accepted fields as a percentage of all expected fields. Each curve uses the ground-truth field count from its evaluation. [Threshold counts](../confidence-thresholds.csv) support reproducing the [published AUGRC results](https://www.llamaindex.ai/blog/what-makes-an-extraction-confidence-score-useful).
