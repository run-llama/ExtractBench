# Advanced usage

Options that apply to both ExtractBench and ExtractBench Pro. Basic usage is in the [README](../README.md#usage).

## Reproducible submission order

Pass `--shuffle_seed 0` to `extract-bench run`, `pipeline run`, or `inference run`
to shuffle test cases after sorting their IDs. The same seed and selected IDs give
all pipelines the same planned order, independent of filesystem discovery order.
Omit the flag to preserve discovery order. Each inference output directory saves
`_submission_order.json` with the seed and ordered IDs; cached results are still
skipped normally. Parallel requests can complete in a different order.

## Limit concurrent source pages

With the `local` (or `runners`) extra installed, add `--max_concurrent_pages 100`
alongside `--max_concurrent 8` to bound both documents and source PDF pages.
The default is no page limit. This option requires readable, unencrypted PDFs;
all source page counts are checked before any submissions.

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

## Box area precision and recall

Use `--auxiliary-metrics` to measure how tightly citations cover the source.
For example, a citation covering half a field and nothing else earns 100%
area precision and 50% area recall. A citation twice the size of the field
that contains it entirely earns 50% precision and 100% recall.

Both metrics use the same row alignment and accepted readings as Grounded F1.
Only correct values with eligible box evidence count. A missing citation or
a citation on the wrong page earns zero for both metrics.

- `extract_unified_bbox_precision` measures the fraction of all cited area
  inside any eligible source for the field. Extra cited pages count in the denominator.
- `extract_unified_bbox_recall` measures the fraction covered at the best-covered
  eligible occurrence. Citing one complete occurrence is enough.

Overlapping boxes count once per page. For multiline evidence, use the union
of the annotated lines, excluding gaps between them. These scores have no IoU
threshold. Grounded F1 still applies its own threshold and line requirements.

Each eligible field has equal weight within a document. A document with no
eligible fields emits neither score. The `avg_` aggregates weight documents
equally and the `micro_` aggregates pool fields across documents.
