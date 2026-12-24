# Advanced usage

Options that apply to both ExtractBench and ExtractBench Pro. Basic usage is in the [README](../README.md#usage).

## Reproducible submission order

Pass `--shuffle_seed 0` to `extract-bench run`, `pipeline run`, or `inference run`
to shuffle test cases after sorting their IDs. The same seed and selected IDs give
all pipelines the same planned order, independent of filesystem discovery order.
Omit the flag to preserve discovery order. Each inference output directory saves
`_submission_order.json` with the seed and ordered IDs; cached results are still
skipped normally. Parallel requests can complete in a different order.

## Source page counts

The next minor dataset releases of ExtractBench (v1.3) and ExtractBench Pro
will include `num_pages` in each JSONL row and downloaded `.test.json` file.
This positive integer counts every physical PDF page, including blank pages.
With current releases, the runner still counts PDF pages as needed.

The runner uses `num_pages` for page limits and provider cost estimates.
Provider-reported usage and billed pages still take precedence for pricing.
If you replace the PDF, update or remove this field.

## Limit concurrent source pages

With `pypdf` installed (included in `runners`), add `--max_concurrent_pages 100`
alongside `--max_concurrent 8` to bound both documents and source PDF pages.
The default is no page limit. With a page limit, the runner counts pages using
`pypdf` in strict mode before submitting any documents. The run stops if a PDF
requires a password, has no pages, or fails strict parsing.

Admission follows input order (or the seeded shuffle). It waits for the next
PDF to fit rather than backfilling smaller PDFs. A PDF larger than the page
budget runs alone. Capacity stays reserved through provider processing,
polling, and retries; cached documents consume no capacity. Document errors
are recorded and subsequent documents continue. These limits bound local
attempts: timed-out remote jobs may still be running after capacity is released.

Each run saves `_admission_plan.json` (limits and source page counts) and
`_admission_events.jsonl` (timestamped admissions, releases, and active counts).
Resuming archives the previous plan and event log under `_admission_history/`
before creating the current session's files, including when cached documents
are skipped. These describe client admission, not backend worker capacity.

## Array row matching

An array-parent field rule can declare row keys, for example `"holdings": {"structural": "match_by:cusip,put_call", "evidence": []}`. Array-record metrics partition top-level arrays by these keys when more than 100 million candidate row pairs remain after exact matches. Each dense assignment has a 100 million-pair memory ceiling.

For auxiliary accuracy, `"entities.aliases": {"structural": "match_by:name"}`
pairs aliases by name within each entity. Omit parent indices for these rules.
Use explicit indices for evidence about a particular row.

## Numeric ranges

Each evidence entry can specify an inclusive `min`, `max`, or both. Omit a
bound to leave that side open. A range can omit `value`. If present, it must
be a finite number within the range.

```json
{
  "_field_rules": {
    "rows[0].amount": {
      "evidence": [
        {"page": 1, "min": 95, "max": 105},
        {"page": 3, "value": 300}
      ]
    }
  }
}
```

Here, 102 can earn grounding credit on page 1 and 300 on page 3. A location
without a value or bounds applies to all readings. Only finite numbers match
a range. Overlapping ranges earn credit once per cell.

For a one-sided range or distinct endpoints, `extract-bench dataset lint`
requires the reference in `expected_output` to match at least one range or
exact reading. Equal endpoints behave like an exact reading for both value
and grounding.

In large tables, broad ranges can make many rows match each other. The number
of candidate pairs can grow quadratically and reach the scorer's memory limit.

## Excluding diagnostic fields from evaluation

Set `exclude_from_metrics: true` to keep a field in extraction outputs while
excluding it from matching and scoring:

```json
{
  "_field_rules": {
    "records[].confidence": {
      "exclude_from_metrics": true,
      "evidence": []
    }
  }
}
```

`[]` applies to every record. Excluded fields cannot be used as `match_by` keys. `source_policy: open_ended` alone does not exclude a field.
Rescore saved outputs after changing exclusions.

## Auxiliary metrics

Add `--auxiliary-metrics` to a run or rescore saved predictions without calling the extraction provider again.

```bash
uv run extract-bench run <pipeline_name> --auxiliary-metrics
uv run extract-bench evaluation run output/<pipeline_name> --test_cases_dir data --auxiliary-metrics
```

By default, evaluation computes Value precision, recall and F1, Page F1, Grounded F1,
and the inputs for confidence coverage and AUGRC. The flag adds the following
diagnostics without changing those scores.

| Metric keys | What they measure |
| --- | --- |
| `accuracy` | JSON similarity against `expected_output`, weighted by leaf count. Extra object keys in the prediction are ignored. |
| `field_accuracy_<key>` | The same comparison for each top-level reference key, reported in `diagnostic_metrics`. |
| `array_record_*` | For documents with scorable top-level arrays, match records one to one in any order and score scalar fields and row subfields. Reports precision, recall, F1, accuracy (equal to recall) and the ratio of predicted to expected rows. |
| `extract_unified_page_precision`, `extract_unified_page_recall` | The components of Page F1. A hit requires a correct value and a citation on an accepted page. |
| `extract_unified_grounded_precision`, `extract_unified_grounded_recall` | The components of Grounded F1. A hit requires a correct value and a citation that passes the box overlap and line requirements. |
| `extract_unified_bbox_precision`, `extract_unified_bbox_recall` | [Box area precision and recall](#box-area-precision-and-recall) measure how much of each citation is relevant and how much of the source it covers. |
| `confidence_scoped_*` | Precision and coverage by threshold, precision at 80% coverage, coverage at 95% precision, precision–coverage AUC and normalized AUC, distinct confidence count, and ROC AUC when defined. |
| `confidence_scoped_output_keyed_precision`, `confidence_full_gt_recall`, `confidence_full_gt_f1` | When confidence scores are available, precision uses predictions with confidence and recall uses all reference leaves. F1 combines the two. |

JSON and array-record scores compare against `expected_output` directly. A reading
accepted through `evidence` can earn full Value F1 credit and still lower these scores.

### Counting grounded fields

Page and Grounded precision divide hits by the number of fields with a citation
that can be checked against the corresponding reference evidence. Recall divides
hits by all reference fields with that type of evidence. A missing citation
therefore costs recall. A document with no reference boxes can still receive
page scores, but has no Grounded scores.

### Box area precision and recall

For a correct value with a single reference box, consider three possible citations.

| Citation | Area precision | Area recall |
| --- | ---: | ---: |
| Covers half the reference and nothing else | 100% | 50% |
| Contains the whole reference in twice the area | 50% | 100% |
| Missing or on the wrong page | 0% | 0% |

Only correct values with eligible box evidence enter these averages. The scorer
uses the same row alignment and accepted readings as Grounded F1. A citation
can earn partial area credit even when it falls below the Grounded F1 overlap
threshold.

- **Area precision** divides cited area inside any accepted source location by
  total cited area across all pages.
- **Area recall** measures the fraction of the best-covered accepted occurrence
  that the citation covers. One complete occurrence earns full recall.

Overlapping boxes count once per page. For multiline evidence, the reference
area is the union of the annotated lines, excluding gaps between them.

Each eligible field has equal weight within a document. A document with no
eligible fields emits neither area score. The `avg_` aggregates weight documents
equally and the `micro_` aggregates pool fields across documents.
