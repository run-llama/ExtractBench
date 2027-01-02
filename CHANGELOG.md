# Changelog

Notable changes to `llama-extract-bench`. This project follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/).

## [Unreleased](https://github.com/run-llama/ExtractBench/compare/v1.2.0...main)

### Added

- `--auxiliary-metrics` now reports [box area precision and recall](docs/advanced-usage.md#box-area-precision-and-recall) for correct values with box evidence. Leaderboard scoring is unchanged.
- Each numeric evidence entry can specify inclusive `min` and `max` bounds with or without an explicit value. Equal endpoints behave like an exact answer. Value F1 and row alignment accept any matching reading once per cell. Grounding uses the locations for those readings and shared evidence.

### Changed

- Every coding agent now offers plain, `_evidence` and `_evidence_confidence` variants. The confidence variant requests scores for every returned value, including explicit nulls.
- Luna's `_evidence_prompt_opt` suffix was renamed to `_prompt_opt_evidence` so the output variant comes last. All other existing coding-agent IDs and historical scores are unchanged.
- Provider errors now include the install command for missing extras. The new SDK minimums are `openai>=3.76.1`, `google-genai>=3.12.0` and `landingai-ade>=1.18.1`.
- Choose the provider extra shown by `extract-bench pipelines`. Replace `openai`, `anthropic`, and `google` with `openai-gpt`, `anthropic-claude`, and `google-gemini` for direct API calls. Replace `openweights` with `vllm`, `nuextract3`, or `lift`. The `runners` extra still installs all providers.
- Page budgeting uses `pypdf`. Lossless PDF compression no longer renders and compares every page before upload. Version 2 of `pdf_preflight` omits `render_dpi` and `pymupdf_version`.
- `Confidence_AUGRC` ranks only the cells a provider returns. A correctly omitted blank field is no longer added as a correct cell at zero confidence, which ranked it below the provider's errors. Published scores are unchanged until results are re-scored.
- Future Claude Code benchmarks use `--bare` for all pipelines, including those that return citations. Previously published scores are unchanged.

### Removed

- Retired the six `*_extract_twostage_parse_agentic_structured_output_text` presets and the `parsed_text` mode for OpenAI, Gemini and Anthropic. Supply your own parser and text extractor using [TwoStageExtractProvider](docs/pipelines.md#two-stage-extraction). To reproduce a retired preset, pin the revision used for that run.
- Retired the DeepSeek page-image pipeline. The published DeepSeek V4.1 Flash score used page images with thinking off. New runs use the `deepseek` extra and native PDF parsing with thinking on.
- Removed `landingai_extract` (LandingAI ADE v1). Use `landingai_ade_v2_extract` for new runs. The two pipelines use different models and citation formats.
- Removed `field_iou`. Use `compute_standard_iou_metrics(gt, pred).iou` for intersection over union. The previous best-box coverage score remains available as `compute_bbox_metrics(gt, pred).iou`.
- Import `set_path` directly from `parse_bench.test_cases.extract_field_paths`. ExtractBench no longer re-exports it.
- Extract field rules reject `expected_value`, `bboxes` and `max_evidence`. Remove `max_evidence` from custom annotations. It never limited scoring. Keep the canonical answer in `expected_output` and use `evidence` entries with `value`, `page` and `bbox` for each location. Use `FieldEvidence` in place of `ExtractFieldBbox`. The loader no longer reconstructs answers from field rules for drift checks.
- Standalone parsing, layout detection and QA inference or evaluation, including their CLI options, provider registrations and report views. Use [ParseBench](https://github.com/run-llama/ParseBench) for parsing and layout.

### Fixed

- Fixed numeric `match_by` keys in auxiliary metrics. Rounding to six significant digits could pair distinct IDs such as the CUSIPs `464287200` and `464287465`. Equivalent forms such as `100` and `"100.00"` or `0` and `-0.0` now share a key. Rescore saved outputs when comparing affected auxiliary metrics across versions. Value F1 is unchanged.

## [1.2.0](https://github.com/run-llama/ExtractBench/compare/v1.0.0...v1.2.0) - 2026-12-10

This release includes the scorer used for the ExtractBench v1.2 leaderboard. Auxiliary metrics are available with `--auxiliary-metrics`.

### Evaluation

- Oversized flat arrays use exact sparse matching when the dense assignment exceeds the row-pair limit. [#229](https://github.com/run-llama/ExtractBench/pull/229)
- Array-record metrics use structural `match_by` keys above the existing 100 million residual row-pair limit. The dataset export and scorer now use array-parent field rules as the sole source of row keys. Migrate any custom `_identity_hints` entries to `match_by` before rescoring.

- Value, page, and grounding metrics treat straight and curly single and double quotes as equivalent in scalar strings and in string elements of primitive arrays. Array comparisons require matching element order, count, and whitespace within each element.

- Extract quality metrics now report `@30m` and `@3h` windows; unsuffixed metrics alias `@30m`. Completed predictions after each deadline receive zero credit for that window. Confidence is pooled separately over the predictions returned within each window. Saved predictions are preserved. Cost and latency statistics include all recorded Extract attempts, independently of quality windows and success. Rescore saved outputs before comparing with older reports.

- Field annotations accept `source_policy: "open_ended"` for generative tasks, distinct from `inferred` classification or regression tasks with a specific target answer. This metadata does not change scoring.

- Removed the seven `extract_evidence_*` metrics and their reporting windows. Use `extract_unified_value_f1`, `extract_unified_page_f1` and `extract_unified_grounded_f1` for comparisons. Existing unified scores are unchanged.

- Value, page, and grounding metrics accept equivalent leading minus glyphs in numeric strings. Rescore cached predictions with the same scorer version when comparing results across this change.

- Removed support for the legacy `repeated_structure` schema and dataset metadata, along with `_eval_row_identity` and the provider promotion toggle. Declare arrays under JSON Schema `properties` and row keys in array-parent `match_by` rules.
- Confidence scoring uses Value F1’s row assignments and field verdicts, including accepted alternative values. Confidence precision, recall, and signal coverage use Value F1 cells, including primitive arrays scored as a unit. Rescore cached predictions to compare confidence results across this change.
- Grounding checks citations against the accepted value that matched and always uses envelope matching. Remove the `bbox_match_mode` argument from calls to `compute_unified_evidence_metrics`. [#148](https://github.com/run-llama/ExtractBench/pull/148)
- Layout diagnostics use ParseBench's attribution scorer, including rotated box overlap and zero for missing reading-order indices. Import helpers from `parse_bench.evaluation.metrics.attribution`. [#130](https://github.com/run-llama/ExtractBench/pull/130)
- Field confidence grading excludes object and array citations and pairs identical rows one-to-one. Rescore cached runs with container confidence before comparing. Published full confidence threshold counts. [#128](https://github.com/run-llama/ExtractBench/pull/128)
- Fixed citation field paths for LlamaExtract and Reducto. [#105](https://github.com/run-llama/ExtractBench/pull/105)
- Preserve unknown citation pages as `null` and read page numbers and dimensions from nested citation metadata. Requires ParseBench 1.0.7 or later. [#107](https://github.com/run-llama/ExtractBench/pull/107)

### Running benchmarks

- Use `--shuffle_seed` for reproducible submission order and `--max_concurrent_pages` to cap concurrent PDF pages. [#74](https://github.com/run-llama/ExtractBench/pull/74) [#75](https://github.com/run-llama/ExtractBench/pull/75)
- Built-in providers load on the first `create_provider` call. [#122](https://github.com/run-llama/ExtractBench/pull/122)
- Download and run ExtractBench Pro through the CLI. [#81](https://github.com/run-llama/ExtractBench/pull/81)
- Run ExtractBench and Pro as [Harbor tasks](docs/harbor.md) with the paper's coding-agent prompt. [#89](https://github.com/run-llama/ExtractBench/pull/89)
- Pro renamed six challenge splits. Cached runs with the original split names can be reused. Harbor task IDs now use document IDs. [#101](https://github.com/run-llama/ExtractBench/pull/101)

### Pipelines and dependencies

- LlamaExtract leaderboard pipelines use Extract 2.6. The Cost Effective and Agentic `_standard_bbox` variants were removed. [#86](https://github.com/run-llama/ExtractBench/pull/86) [#87](https://github.com/run-llama/ExtractBench/pull/87)
- LlamaExtract results retain API latency and state transitions. Agentic Plus Max Effort uses reported billing when available. [#76](https://github.com/run-llama/ExtractBench/pull/76) [#114](https://github.com/run-llama/ExtractBench/pull/114)
- Added Parseur AI Vision, Extend Operator, Gemini 4 Argon, and more Codex pipelines. The Extend Performance and Max Context pipelines now use Review Agent. [#85](https://github.com/run-llama/ExtractBench/pull/85) [#90](https://github.com/run-llama/ExtractBench/pull/90) [#98](https://github.com/run-llama/ExtractBench/pull/98) [#104](https://github.com/run-llama/ExtractBench/pull/104) [#124](https://github.com/run-llama/ExtractBench/pull/124)
- Added Sarvam Extract pipelines (`sarvam_extract_basic`, `sarvam_extract_advanced`).
- Added Muse Code extract pipelines for Meta Muse Ember 1.0 and 1.1 (`muse_code_extract_ember_*`). `CliHarness` accepts a custom version pattern for CLIs whose `--version` output differs from Codex and Claude Code.
- Layout average precision uses ParseBench, removing the direct scikit-learn dependency. [#116](https://github.com/run-llama/ExtractBench/pull/116)

### Leaderboards

- Costs are computed by averaging each document's USD per page, with equal weighting given to all documents. Use recorded totals for full-run budgets. [#108](https://github.com/run-llama/ExtractBench/pull/108)
- Pro reports scores with and without the 30-minute scoring cutoff. [#91](https://github.com/run-llama/ExtractBench/pull/91)
- Leaderboard CSVs include pipeline and reasoning settings. Submissions set `include_in_rankings` explicitly. [#113](https://github.com/run-llama/ExtractBench/pull/113) [#120](https://github.com/run-llama/ExtractBench/pull/120)
- Published confidence AUGRC and acceptance curves. [#126](https://github.com/run-llama/ExtractBench/pull/126) [#127](https://github.com/run-llama/ExtractBench/pull/127)

## [1.0.0](https://github.com/run-llama/ExtractBench/tree/v1.0.0) - 2026-10-01

### Packaging and APIs

- Install from PyPI as `llama-extract-bench`. Use the `extract-bench` CLI and `extract_bench` Python package.
- Added per-provider extras and `extract-bench version`. The `runners` extra installs all provider SDKs.
- Shared schemas and helpers with `parse-bench>=1.0.2` while keeping their ExtractBench import paths.
- `extract_bench.extensions` exposes registration hooks for providers, pipelines, products, output models, and layout adapters.
- `ExtractEvaluator.compute_metrics()` exposes metrics and normalized scoring inputs. Compatible extraction test cases can use their own model classes.
- `compute_unified_evidence_metrics(..., graded_cells=...)` exposes per-cell grounding verdicts.
- Added `ProviderTerminalCheckpointError`, `CloseOnceClient`, `format_field_path`, `field_citations_from_raw`, and `ToolResultWithImages` for provider integrations.

### Evaluation

- Unified Value F1 applies declared schema defaults to omitted fields, scores nested primitive arrays as single cells, and uses nested fields when matching rows.
- Grounding requires citations to cover the full coarse evidence envelope. Invalid predicted boxes count as misses.
- JSON subset scoring preserves ground truth across runs. In unweighted mode, a nonempty prediction against an empty expected list scores zero.
- Removed legacy extract metrics. Use unified Value F1 and grounded F1 for the published task.
- Evaluator crashes and timeouts count as one zero per pipeline and document. Stalled workers restart for datasets with sidecars up to 1 MiB.
- Added `confidence_signal_coverage` to report the share of emitted scalar fields with finite confidence scores.
- Added `FieldEvidence.layer` for evidence geometry and support for `layout_line` and `layout_word` rules.

### CLI and providers

- Added `dataset lint` to validate extraction test cases and `evaluation score_case` to score a single prediction.
- Dataset discovery deduplicates same-stem inputs, skips artifact directories, and recognizes versioned dataset paths. `evaluation run` accepts a pipeline output root directly.
- External providers receive randomized filenames by default. Set `randomize_external_filename: false` to opt out.
- `inference renormalize` can reprice saved OpenAI Responses and Codex results.
- Added DeepSeek V4.1 Flash and DeepInfra GLM-5.3 Flash pipelines and updated OpenAI and Gemini pricing.
- Codex can retry all-null output and accept pipeline-specific prompt instructions. Claude Code supports `non_zdr: true`.
- Fixed Extend schema submission for properties named `id` and arrays of empty objects.
- Removed the `tqdm` dependency.
