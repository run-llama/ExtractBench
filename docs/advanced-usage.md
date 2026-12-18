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
