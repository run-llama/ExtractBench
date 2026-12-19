# ExtractBench

**ExtractBench** &nbsp;
[![Website](https://img.shields.io/badge/Website-extractbench.ai-blue)](https://www.extractbench.ai/)
[![arXiv](https://img.shields.io/badge/arXiv-2607.29677-b31b1b.svg)](https://arxiv.org/abs/2607.29677)
[![Dataset](https://img.shields.io/badge/HuggingFace-Dataset-yellow)](https://huggingface.co/datasets/llamaindex/ExtractBench)
[![Papers with Code:ExtractBench](https://paperswithcode.co/api/v1/papers/2607.29677/leaderboard-badge.svg?eval=35030&live=1)](https://paperswithcode.co/api/v1/papers/2607.29677/leaderboard-badge-link?eval=35030)
<br>
**ExtractBench Pro** &nbsp;
[![Website](https://img.shields.io/badge/Website-extractbench.ai%2Fpro-blue)](https://www.extractbench.ai/pro/)
[![Dataset](https://img.shields.io/badge/HuggingFace-Dataset-yellow)](https://huggingface.co/datasets/llamaindex/ExtractBenchPro)

**ExtractBench** is a benchmark for **schema-guided extraction** from enterprise documents. Given a document and a user-defined JSON Schema, a system must return schema-valid JSON with the correct values, *every* record of each repeated structure, missing fields marked `null` rather than invented, and source evidence for each value.

A schema defines one extraction task, and all documents of that type share it: one invoice schema covers invoices from every vendor, however different each one looks. Enterprises write a new schema for almost every workflow, so a system cannot be tuned to a fixed template. It has to handle schemas and documents it has never seen. And because agents increasingly act on extracted values before anyone reviews them, one truncated schedule or one invented value becomes a wrong payment or a wrong decision. The benchmark therefore scores completeness and traceability.

This repository hosts two benchmarks. They share the task, the evaluator, the metrics, and the harness; they differ in their documents and in what makes a value hard to extract.

| Benchmark | What makes it hard | Size | Documents | Dataset | Details |
|---|---|---|---|---|---|
| **ExtractBench** | Long lists, needles in long documents, dense forms, scans, and handwriting | 370 documents, 4,869 pages, 67 document types | Real public records, plus synthetic long lists rendered from real layouts | [llamaindex/ExtractBench](https://huggingface.co/datasets/llamaindex/ExtractBench) | [docs/extractbench.md](docs/extractbench.md) · [launch post](https://www.llamaindex.ai/blog/introducing-extractbench) |
| **ExtractBench Pro** | Values read off charts and drawings, counted under house rules, or decoded with custom terminology | 100 documents, 2,622 pages, 86 document types | Synthetic, derived from real long-tail documents | [llamaindex/ExtractBenchPro](https://huggingface.co/datasets/llamaindex/ExtractBenchPro) | [docs/extractbench-pro.md](docs/extractbench-pro.md) · [launch post](https://www.llamaindex.ai/blog/introducing-extractbench-pro) |

<p align="center">
  <img src="docs/extractbench_teaser.png" alt="ExtractBench: JSON Schema and document in; JSON plus evidence out; scored on value F1, grounding F1, challenge tags, and cost" width="100%">
</p>

## Leaderboards

[ExtractBench](#extractbench-leaderboard) · [ExtractBench Pro](#extractbench-pro-leaderboard) · [Submit results](#submitting-results)

Models and prices reflect each provider's official documentation; each system uses its recommended configuration.

Scores are percentages; costs are USD. The best score in each metric is **bold**; the second-best distinct score is <u>underlined</u>.

Report costs using each provider's official public prices intended to remain in effect indefinitely, excluding discounts, free credits, and other promotions. Permanent changes to those prices change reported costs; temporary offers do not.

<details>
<summary><strong>Metric details</strong></summary>

- **Value F1:** F1 of extracted values, averaged across documents. Each document has equal weight, regardless of its length.
- **Grounding F1:** requires a correct value and a citation to its source. Word-level grounding checks the box on the cited page at an IoU threshold of 0.5. Page-level grounding checks the page alone.
- **% Perfect:** percentage of documents with 100% Value F1.

Extract quality metrics report two completion windows: `@30m` and `@3h`. Unsuffixed metrics alias the official `@30m` scores. A document completed after a window receives zero credit for that window; completion exactly at the deadline counts. Confidence is pooled over predictions returned within each window. Saved predictions are retained. Cost and latency statistics always include recorded spend and time from all Extract attempts, including failed attempts and predictions beyond either quality window.

</details>

### ExtractBench leaderboard

All 370 documents in v1.2 have both page and box annotations. Each document contributes equally to the overall mean. See the [v1.2 scoring details](docs/extractbench.md#grounding-coverage) for field coverage and averaging.

<!-- LEADERBOARD:START -->
**Unified value F1** — rows are ordered by Overall Value F1, then lower cost.

| Rank | Provider | Category | Overall | Short | Medium | Long | AUGRC | ¢ / Page |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | PageIndex Page Extract 2 | Specialized APIs | **98.35** | **98.41** | **98.23** | **98.33** | 0.001574 | 3.00¢ |
| 2 | LlamaExtract Agentic Plus | LlamaExtract | <u>97.93</u> | <u>98.21</u> | 97.42 | 96.90 | 0.007808 | 7.50¢ |
| 3 | Datalab Accurate | Specialized APIs | 97.59 | 97.52 | <u>97.69</u> | 97.93 | 0.0009026 | 1.50¢ |
| 4 | Extend Operator | Specialized APIs | 97.54 | 97.86 | 96.58 | <u>98.19</u> | 0.008688 | 6.00¢ |
| 5 | LlamaExtract Agentic | LlamaExtract | 97.41 | 97.27 | 97.66 | 97.79 | 0.007687 | 3.12¢ |
| 6 | Reducto Deep Extract | Specialized APIs | 97.20 | 97.41 | 96.94 | 95.82 | 0.01863 | 6.35¢ |
| 7 | Datalab Balanced | Specialized APIs | 97.16 | 97.21 | 97.20 | 96.33 | 0.01245 | 0.75¢ |
| 8 | Pulse (Effort) | Specialized APIs | 97.16 | 97.87 | 96.26 | 92.61 | 0.007888 | 10.50¢ |
| 9 | Codex (GPT-6.1 Sol) | Coding Agents | 96.92 | 97.77 | 95.74 | 92.03 | — | 7.13¢ |
| 10 | Sarvam Extract (Advanced) | Specialized APIs | 96.28 | 96.92 | 95.19 | 93.61 | 0.01689 | 2.50¢ |

Top 10 of 67 ranked systems — all results in [leaderboard.csv](leaderboard.csv).
<!-- LEADERBOARD:END -->

<!-- GROUNDING:START -->
**Grounding F1** — rows are ordered by overall word-level grounding F1.

<table>
  <thead>
    <tr><th rowspan="2">Rank</th><th rowspan="2">Provider</th><th colspan="4">Word-level grounding F1</th><th colspan="4">Page-level grounding F1</th></tr>
    <tr><th align="right">Overall</th><th align="right">Short</th><th align="right">Medium</th><th align="right">Long</th><th align="right">Overall</th><th align="right">Short</th><th align="right">Medium</th><th align="right">Long</th></tr>
  </thead>
  <tbody>
    <tr><td align="right">1</td><td>PageIndex Page Extract 2</td><td align="right"><strong>91.71</strong></td><td align="right"><strong>92.15</strong></td><td align="right"><strong>91.71</strong></td><td align="right">86.08</td><td align="right"><strong>97.43</strong></td><td align="right"><strong>97.79</strong></td><td align="right"><strong>96.56</strong></td><td align="right"><u>97.24</u></td></tr>
    <tr><td align="right">2</td><td>Codex (GPT-6.1 Sol)</td><td align="right"><u>89.86</u></td><td align="right"><u>90.80</u></td><td align="right">87.66</td><td align="right">88.76</td><td align="right">92.11</td><td align="right">91.72</td><td align="right">93.29</td><td align="right">91.20</td></tr>
    <tr><td align="right">3</td><td>Codex (GPT-6.1 Terra)</td><td align="right">87.50</td><td align="right">89.84</td><td align="right">83.63</td><td align="right">77.03</td><td align="right">89.59</td><td align="right">90.04</td><td align="right">89.89</td><td align="right">82.43</td></tr>
    <tr><td align="right">4</td><td>Gemini CLI (Gemini 4 Hydrogen)</td><td align="right">86.99</td><td align="right">89.10</td><td align="right">81.70</td><td align="right">86.35</td><td align="right">87.86</td><td align="right">89.31</td><td align="right">84.69</td><td align="right">85.14</td></tr>
    <tr><td align="right">5</td><td>LlamaExtract Agentic Plus</td><td align="right">86.46</td><td align="right">85.73</td><td align="right"><u>87.82</u></td><td align="right"><strong>88.94</strong></td><td align="right">92.17</td><td align="right">90.89</td><td align="right"><u>95.12</u></td><td align="right">93.89</td></tr>
    <tr><td align="right">6</td><td>LlamaExtract Agentic</td><td align="right">86.05</td><td align="right">85.28</td><td align="right">87.46</td><td align="right"><u>88.77</u></td><td align="right">91.56</td><td align="right">89.93</td><td align="right">94.99</td><td align="right">95.29</td></tr>
    <tr><td align="right">7</td><td>Parseur (AI Engine v4)</td><td align="right">84.29</td><td align="right">85.09</td><td align="right">82.62</td><td align="right">82.26</td><td align="right">90.75</td><td align="right">91.76</td><td align="right">88.19</td><td align="right">90.51</td></tr>
    <tr><td align="right">8</td><td>LlamaExtract Cost-Effective</td><td align="right">83.74</td><td align="right">83.74</td><td align="right">83.54</td><td align="right">84.74</td><td align="right">89.30</td><td align="right">88.70</td><td align="right">90.88</td><td align="right">89.11</td></tr>
    <tr><td align="right">9</td><td>Antigravity CLI (Gemini 4 Hydrogen)</td><td align="right">83.09</td><td align="right">85.00</td><td align="right">78.47</td><td align="right">81.75</td><td align="right">84.13</td><td align="right">86.07</td><td align="right">79.87</td><td align="right">80.55</td></tr>
    <tr><td align="right">10</td><td>Claude Code (Opus 5.5)</td><td align="right">80.50</td><td align="right">82.26</td><td align="right">76.81</td><td align="right">76.44</td><td align="right">86.36</td><td align="right">86.57</td><td align="right">87.28</td><td align="right">79.11</td></tr>
  </tbody>
</table>

Top 10 of 67 ranked systems — all results in [leaderboard.csv](leaderboard.csv).
<!-- GROUNDING:END -->

### ExtractBench Pro leaderboard

<!-- PRO_LEADERBOARD:START -->
The 30-minute leaderboard is ordered by % Perfect, then Value F1, then lower cost.

| Rank | Provider | Category | % Perfect | Value F1 | Grounding F1 | AUGRC | ¢ / Page |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | PageIndex Page Extract 2 Pro | Specialized APIs | **74** | **95.52** | 63.50 | 0.0004418 | 10.00¢ |
| 2 | Datalab Accurate | Specialized APIs | <u>66</u> | 92.63 | 52.14 | 0.04844 | 1.50¢ |
| 3 | Extend Operator | Specialized APIs | 65 | 89.02 | 56.24 | 0.008547 | 25.38¢ |
| 4 | LlamaExtract Agentic Plus (Max Effort) | LlamaExtract | 63 | 93.16 | 63.85 | 0.001349 | 35.59¢ |
| 5 | Codex GPT-6 Astra | Coding Agents | 58 | <u>94.53</u> | **70.97** | — | 95.20¢ |
| 6 | LlamaExtract Agentic Plus | LlamaExtract | 51 | 88.96 | 61.41 | 0.004693 | 7.50¢ |
| 7 | Claude Code Opus 5.5 | Coding Agents | 51 | 74.87 | 45.29 | — | 41.20¢ |
| 8 | LlamaExtract Agentic | LlamaExtract | 50 | 83.34 | 61.24 | 0.005612 | 3.12¢ |
| 9 | Gemini CLI (Gemini 4 Hydrogen) | Coding Agents | 42 | 63.88 | 43.88 | — | 43.89¢ |
| 10 | Datalab Balanced | Specialized APIs | 40 | 84.80 | 52.03 | 0.04782 | 0.75¢ |

Top 10 of 23 ranked systems — all results in [leaderboard-pro.csv](leaderboard-pro.csv). Scores with no time limit are also available there.
<!-- PRO_LEADERBOARD:END -->

### Submitting results

Open a PR updating [leaderboard.csv](leaderboard.csv) or [leaderboard-pro.csv](leaderboard-pro.csv), with your pipeline configuration and evaluation reports. Set `include_in_rankings` to `true` or `false` on every row; `false` retains the result in the CSV and excludes it from public rankings. Scores are percentages except for raw AUGRC. Costs are computed by averaging each document's USD per page, with equal weighting given to all documents. Regenerate the tables with `uv run python scripts/update_readme.py`.

`Pipeline` is the registered pipeline name, empty when none is registered. `Reasoning` is the reasoning or thinking level the run used (`off`, `low`, `medium`, `high`, `xhigh`), including a CLI or API default the pipeline leaves unset. `default` means a model or server default that the run did not record. It is empty for systems without a reasoning setting.

The rows each CSV needs are described in [ExtractBench: submitting results](docs/extractbench.md#submitting-results) and [ExtractBench Pro: submitting results](docs/extractbench-pro.md#submitting-results). For Pro, include the overall (`all`) row and all six challenge rows, with scores for both time-limit views.

<details>
<summary><strong>Inclusion criteria</strong></summary>

1. The model or API needs to be publicly accessible, either via open weights or a self-serve API that any user can sign up for.
2. The benchmark run needs to finish within a reasonable time (roughly single-digit hours).
3. We can adjust concurrency based on the provider's recommended settings, but providers should not require custom framework changes, so the evaluation stays fair across models.

</details>

## Quick Start

**Prerequisites:** Create a `.env` file with the API key for the extraction system you want to evaluate (see [Configuration](#configuration)).

```bash
# Install from PyPI (pick the extras for the systems you want to run)
pip install "llama-extract-bench[runners]"    # every provider SDK
pip install "llama-extract-bench[llamaextract]" # or just one, e.g. llamaextract / openai / anthropic / google

# Or, from a checkout of this repo
uv sync --extra runners

# Quick test run on ExtractBench (6 documents — good for trying things out)
# (drop the `uv run` prefix if you installed from PyPI)
uv run extract-bench run llamaextract_agentic --test

# Full ExtractBench run (replace with any pipeline name, see "Pipelines" below)
uv run extract-bench run llamaextract_agentic

# Full ExtractBench Pro run
uv run extract-bench run llamaextract_agentic --dataset pro

# View interactive reports in your browser
uv run extract-bench serve llamaextract_agentic
uv run extract-bench serve output-pro/llamaextract_agentic
```

> [!WARNING]
> A full run calls a metered API. Start with `--test` on ExtractBench, which runs 6 documents.
> Pro has no `--test` subset; run one challenge with `--group` instead.
> Cost accounting: [ExtractBench](docs/extractbench.md#cost-of-a-full-run), [ExtractBench Pro](docs/extractbench-pro.md#cost-of-a-full-run).

## Datasets

Both datasets are hosted on Hugging Face and download automatically the first time you run a pipeline. Pass `--dataset pro` to any `run`, `download`, or `status` command to use ExtractBench Pro.

| | ExtractBench | ExtractBench Pro |
|---|---|---|
| Hugging Face | [`llamaindex/ExtractBench`](https://huggingface.co/datasets/llamaindex/ExtractBench) | [`llamaindex/ExtractBenchPro`](https://huggingface.co/datasets/llamaindex/ExtractBenchPro) |
| `--dataset` | `extractbench` (default) | `pro` |
| Local data | `data/` | `data-pro/` |
| Results | `output/` | `output-pro/` |
| `--group` values | `short`, `medium`, `long` | `interpretation_rules`, `custom_terminology`, `conditional_aggregation`, `relational_diagrams`, `charts_and_maps`, `long_single_pages` |
| `--test` subset | 6 documents | none |
| Splits, tags, sources, ground truth | [docs/extractbench.md](docs/extractbench.md) | [docs/extractbench-pro.md](docs/extractbench-pro.md) |

To manage the data manually:

```bash
# ExtractBench
uv run extract-bench download            # full dataset
uv run extract-bench download --test     # 6-document test dataset
uv run extract-bench status              # check readiness and show summary statistics

# ExtractBench Pro
uv run extract-bench download --dataset pro
uv run extract-bench status --dataset pro
```

Each download writes a `<stem>.pdf` and `<stem>.test.json` per document and records the Hugging Face revision in a manifest. Re-running `download` resumes an incomplete download or refreshes a changed dataset.

## Pipelines

A **pipeline** is an extraction system or configuration you want to evaluate. Run `uv run extract-bench pipelines` for the live list, or see [docs/pipelines.md](docs/pipelines.md). The pipeline names behind each leaderboard row are listed in [ExtractBench: leaderboard pipelines](docs/extractbench.md#leaderboard-pipelines) and [ExtractBench Pro: leaderboard pipelines](docs/extractbench-pro.md#leaderboard-pipelines).

> [!NOTE]
> Coding-agent pipelines execute local shell commands against benchmark documents. Run them in a container or VM.

The parse and layout-detection rosters inherited from [ParseBench](https://github.com/run-llama/ParseBench) are still registered and runnable by name; list them with `extract-bench pipelines --parse`, `--layout`, or `--all`. They are hidden from the default listing because this benchmark scores extraction; the two-stage extract pipelines use them internally as their parse stage.

## Metrics

Both benchmarks use the same deterministic evaluator. Within a document, a field with an annotated page counts toward page-level grounding. A field with an annotated box counts toward word-level grounding. Each grounding metric measures recall over those eligible reference fields and precision over citation claims aligned to them.

- **Unified value F1** — whether the extracted *values* match the expected output, under one definition for scalar fields and arrays of records. Each output is flattened into cells, one per scalar field and per aligned record subfield, and a cell is correct when it matches its expected counterpart after normalization. Precision, recall, and F1 are computed over these cells per document; slices report unweighted document means.
- **Word-level grounding F1** — a field is grounded-correct only when its value is accepted *and* its citation matches an accepted evidence region for that value on the same page at IoU ≥ 0.5. For a multiline region, the citation must also touch every annotated line inside the region.
- **Page-level grounding F1** — the same rule against the cited source page instead of the box: a field counts only when its value is accepted and the page it cites is correct.

<details>
<summary><strong>How the unified value F1 is computed</strong></summary>

- **Array alignment.** Record arrays use Hungarian matching by default. An array-parent rule with `structural: "ordered"` uses sequence alignment to maximize matching values while preserving relative row order. Unmatched expected records lower recall, and surplus predictions lower precision.
- **Normalization.** Matching is deterministic and mostly exact. Dates in eight written formats canonicalize to ISO form. String matching collapses whitespace and treats straight and curly quotes as equivalent. Numbers use exact equality by default.
- **Numeric ranges.** Each evidence entry can specify an inclusive `min`, `max`, or both. The `value` is optional for a range. If supplied, it must be a finite number within the bounds. Equal endpoints have the same value and grounding behavior as an exact reading. Value F1 accepts the reference in `expected_output` or any matching evidence entry. If any range is one-sided or has distinct endpoints, dataset lint requires at least one range or exact reading to cover the reference. Overlapping ranges earn one cell of credit. Only matching readings and shared evidence qualify for grounding on fields with ranges.
  ```json
  {
    "_field_rules": {
      "rows[0].amount": {
        "evidence": [
          {"page": 1, "value": 100, "min": 95, "max": 105},
          {"page": 3, "min": 190, "max": 210},
          {"page": 4, "value": 300}
        ]
      }
    }
  }
  ```
  In this example, 102 earns value credit and can be grounded on page 1. Page 3 supports any number from 190 through 210. A location without a value or bounds is shared. The number 300 must match exactly. Numeric strings and booleans cannot satisfy a range.
- **Range performance.** One range can change the best pairing across an unordered table, so the scorer keeps exact rows available for reassignment. Narrow ranges usually add few candidate pairs. Broad, partially overlapping ranges can create a quadratic number of pairs and reach the sparse assignment memory limit. A flat column that accepts every prediction for every reference adds constant credit and can be skipped during value assignment.
- **Missing values.** An omitted key scores as an explicit `null`, every scalar field enters both denominators, and a correct `null` on a blank field is credited. Only repeated records move precision and recall apart, so a gap between them means records were dropped or invented.

</details>

Failed and missing documents score zero rather than being dropped, so a pipeline cannot raise its average by erroring out on the documents it finds hardest.

## Usage

### Running the Benchmark

The `run` command runs inference, evaluates against ground truth, and generates reports. Add `--dataset pro` to run ExtractBench Pro:

```bash
# Evaluate an extraction system on the whole benchmark
uv run extract-bench run <pipeline_name>
uv run extract-bench run <pipeline_name> --dataset pro

# Evaluate a single split (ExtractBench) or challenge (Pro) only
uv run extract-bench run <pipeline_name> --group short
uv run extract-bench run <pipeline_name> --dataset pro --group custom_terminology

# Skip calling the extraction system — just re-evaluate existing results
uv run extract-bench run <pipeline_name> --skip_inference

# Control how many documents are processed in parallel
uv run extract-bench run <pipeline_name> --max_concurrent 10

# Run on the small ExtractBench test dataset only
uv run extract-bench run <pipeline_name> --test
```

For a reproducible submission order (`--shuffle_seed`), a cap on concurrent source pages (`--max_concurrent_pages`), and structural row keys in annotations, see [docs/advanced-usage.md](docs/advanced-usage.md).

Use `--auxiliary-metrics` to compute JSON subset accuracy, array-record metrics, field accuracy, page and box grounding precision and recall, and additional confidence diagnostics. These metrics are off by default. The default evaluation computes the metrics used for public leaderboard scoring, including Value precision, recall, and F1, Page and Grounded F1, and the inputs for confidence coverage and AUGRC.

```bash
uv run extract-bench run <pipeline_name> --auxiliary-metrics
uv run extract-bench evaluation run output/<pipeline_name> --test_cases_dir data --auxiliary-metrics
```

To include [Datalab’s OmniExtractBench scorer](https://github.com/datalab-to/omni_extract_bench/blob/main/docs/METRIC_SPEC.md) in a new run, add the `omniextractbench` extra alongside your provider and pass `--omniextractbench`.

```bash
uv run --extra llamaextract --extra omniextractbench extract-bench run llamaextract_agentic --omniextractbench
```

OmniExtractBench scores against the canonical `expected_output` only, so alternate readings accepted by ExtractBench can score as mismatches.

### Viewing & Comparing Results

Pipeline names resolve to `output/<name>`; pass `output-pro/<name>` paths for Pro results.

```bash
# View reports in your browser (needed because browsers block PDF rendering from file:// URLs)
uv run extract-bench serve <pipeline_name>
uv run extract-bench serve output-pro/<pipeline_name>

# Compare two extraction systems side-by-side
uv run extract-bench compare <pipeline_a> <pipeline_b>
uv run extract-bench compare output-pro/<pipeline_a> output-pro/<pipeline_b>

# Generate a leaderboard across all evaluated systems
uv run extract-bench leaderboard
uv run extract-bench leaderboard --output_dir output-pro

# Leaderboard for specific systems only
uv run extract-bench leaderboard llamaextract_agentic llamaextract_cost_effective
```

<details>
<summary><strong>Advanced Subcommands</strong></summary>

For fine-grained control over individual steps:

```bash
# Run inference only (call the extraction system, don't evaluate)
uv run extract-bench inference run <pipeline_name> data/short --output_dir output

# Run evaluation only (on existing inference results)
uv run extract-bench evaluation run output/<pipeline_name> --test_cases_dir data

# Generate detailed HTML report from evaluation results
uv run extract-bench analysis generate_report --evaluation_dir ./output/<pipeline_name>
```

Standalone extraction evaluation requires `expected_output` in each `.test.json`. Field rules supply alternative answers and evidence locations. They cannot substitute for the reference document.

With `--export_html=False`, evaluation skips collecting per-field grounding verdicts. To include them later, rerun `evaluation run` on the saved predictions with `--export_html=True`. This does not rerun inference.

</details>

<details>
<summary><strong>Evaluating Your Own System</strong></summary>

To add a new extraction system, use [Claude Code](https://claude.ai/code):

```bash
/integrate-pipeline <name> <API docs or SDK link>
```

This creates the provider, registers the pipeline, and updates docs. The skill definition lives in [`.claude/commands/integrate-pipeline.md`](.claude/commands/integrate-pipeline.md) and can be adapted for other AI coding agents.

</details>

### Harbor

[ExtractBench](https://huggingface.co/datasets/llamaindex/ExtractBench) and
[ExtractBench Pro](https://huggingface.co/datasets/llamaindex/ExtractBenchPro) are
available as Harbor tasks. With Harbor 0.24.0+, Docker, Git LFS, and your model's
API credentials configured, these commands download the tasks and run an agent:

```bash
git lfs install
harbor run --repo https://huggingface.co/datasets/llamaindex/ExtractBench -p tasks \
  -a codex -m <model_name> --allow-agent-host <model_api_host>
harbor run --repo https://huggingface.co/datasets/llamaindex/ExtractBenchPro -p tasks \
  -a codex -m <model_name> --allow-agent-host <model_api_host>
```

Replace `<model_name>` and `<model_api_host>` with your model and its API hostname. Add
`-l 1 -n 1` to try a single task. See [Harbor usage](docs/harbor.md) for downloading
without running, local runs, and scoring details.

## Configuration

### API Keys

Each pipeline calls a specific system's API. You only need the key for the system you want to evaluate. Add it to a `.env` file at the project root (see [.env.example](.env.example) for the full list):

```bash
# Only add the keys you need. For example, to evaluate LlamaExtract:
LLAMA_CLOUD_API_KEY=...

# To evaluate OpenAI-based pipelines:
OPENAI_API_KEY=...

# To evaluate Anthropic-based pipelines (including claude_code_extract_*):
ANTHROPIC_API_KEY=...

# To evaluate Google-based pipelines:
GOOGLE_API_KEY=...

# API key for the Codex model proxy:
CODEX_API_KEY=...
```

ExtractBench does not use LLM-as-a-judge; all value scoring is deterministic. Your keys only ever call the extraction system you are evaluating.

Coding-agent pipelines require Docker and a pinned CLI version. See [Isolated coding agents](docs/isolated-agents.md) for image setup and a runnable example.

### CLI Reference

| Command | Description |
|---------|-------------|
| `extract-bench run` | Evaluate an extraction system end-to-end (inference + evaluation + reports) |
| `extract-bench download` | Download original ExtractBench; add `--dataset pro` for Pro |
| `extract-bench status` | Check dataset readiness (`--dataset pro` for Pro) |
| `extract-bench pipelines` | List extraction pipelines (`--parse`, `--layout`, `--all` for the rest) |
| `extract-bench compare` | Compare results from two systems side-by-side |
| `extract-bench leaderboard` | Generate a leaderboard across all evaluated systems |
| `extract-bench serve` | View HTML reports in your browser (with PDF rendering support) |

Advanced subcommands: `inference`, `evaluation`, `analysis`, `pipeline`, `data`

<details>
<summary><strong>Output Structure</strong></summary>

ExtractBench results go to `output/`, with one directory per split. Pro results go to `output-pro/`, with one directory per challenge.

```
output/                                      # output-pro/ for ExtractBench Pro
├── _leaderboard.html                        # Cross-pipeline leaderboard
└── <pipeline_name>/
    ├── short/                               # one directory per split or challenge
    │   ├── *.result.json                    # Inference results
    │   ├── _evaluation_report.json          # Evaluation summary
    │   ├── _evaluation_report_detailed.html # Interactive detailed report
    │   ├── _evaluation_results.csv          # Per-example CSV
    │   └── _evaluation_report.md            # Markdown summary
    ├── medium/  (same structure)
    ├── long/    (same structure)
    ├── _errors.json                         # Per-document inference failures
    └── _metadata.json                       # Run metadata
```

</details>

<details>
<summary><strong>Project Structure</strong></summary>

```
src/extract_bench/
├── cli.py                           # Fire CLI entry point
├── pipeline/cli.py                  # End-to-end pipeline orchestration
├── data/
│   ├── download.py                  # HuggingFace dataset download
│   └── cli.py                       # Data management CLI
├── inference/
│   ├── runner.py                    # Batch inference with concurrency
│   ├── pipelines/                   # Pipeline registry (extract, parse, layout)
│   └── providers/                   # Provider implementations per product type
├── evaluation/
│   ├── runner.py                    # Parallel evaluation + failure penalties
│   ├── evaluators/                  # Product-specific evaluators
│   ├── metrics/extract/             # Unified value F1, grounding, record matching
│   └── reports/                     # CSV, HTML, markdown export
├── analysis/
│   ├── detailed_report.py           # Interactive per-split HTML report
│   └── comparison.py                # Pipeline comparison
├── test_cases/
│   ├── loader.py                    # Load test cases (JSONL or sidecar .test.json)
│   └── schema.py                    # TestCase types (Extract, Parse, LayoutDetection)
└── schemas/
    ├── pipeline_io.py               # InferenceRequest, InferenceResult
    ├── evaluation.py                # EvaluationResult, EvaluationSummary
    └── product.py                   # ProductType enum
```

</details>

## Citation

```bibtex
@misc{zhang2026extractbenchbenchmarkschemaguidedenterprise,
  title={ExtractBench: A Benchmark for Schema-Guided Enterprise Document Extraction},
  author={Boyang Zhang and Adrian Lyjak and Eli Stewart and Zhaoqi Li and Simon Suo},
  year={2026},
  eprint={2607.29677},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2607.29677},
}
```

## Links

- **ExtractBench dataset**: [llamaindex/ExtractBench](https://huggingface.co/datasets/llamaindex/ExtractBench) · [details](docs/extractbench.md) · [launch post](https://www.llamaindex.ai/blog/introducing-extractbench)
- **ExtractBench Pro dataset**: [llamaindex/ExtractBenchPro](https://huggingface.co/datasets/llamaindex/ExtractBenchPro) · [details](docs/extractbench-pro.md) · [launch post](https://www.llamaindex.ai/blog/introducing-extractbench-pro) · [website](https://www.extractbench.ai/pro/)
- **Code**: [run-llama/ExtractBench](https://github.com/run-llama/ExtractBench)
- **ParseBench**: [run-llama/ParseBench](https://github.com/run-llama/ParseBench) — A Document Parsing Benchmark for AI Agents

## License

The code and both datasets (ExtractBench and ExtractBench Pro) are released under the [Apache 2.0 License](LICENSE).
