# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "llama-extract-bench @ git+https://github.com/run-llama/ExtractBench.git@09a83a2f010123c9f4b34d89520a625f2c1b8308",
#   "pypdf[crypto]>=7.4.2",
# ]
# ///
"""Score one saved ExtractBench v1.2 pipeline and write one leaderboard.csv row."""

import argparse
import csv
import json
import math
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from statistics import mean
from typing import Any

from extract_bench.data.download import SPLITS, is_dataset_ready, read_manifest
from extract_bench.evaluation.evaluators.extract import ExtractEvaluator
from extract_bench.evaluation.metrics.extract.confidence_scoped.summary import pooled_leaderboard_confidence
from extract_bench.evaluation.score_case import load_extract_test_case
from extract_bench.evaluation.scoring_windows import CONFIDENCE_SIGNAL_COVERAGE
from extract_bench.evaluation.stats import apply_cost_sidecar, build_cost_stats
from extract_bench.schemas.evaluation import MetricValue
from extract_bench.schemas.pipeline_io import InferenceResult

REVISION = "d56cdd69b8baa247d18b6db592309cdb7e3dadfd"
LEADERBOARD = Path(__file__).resolve().parents[1] / "leaderboard.csv"
QUALITY = {
    "": "value_f1",
    "P": "value_precision",
    "R": "value_recall",
    "Word_Grounding": "grounded_f1",
    "Page_Grounding": "page_f1",
}


@dataclass
class Document:
    scores: dict[str, float]
    confidence: MetricValue | None
    cost_per_page: Decimal | None
    latency_ms: float | None


def predictions(directory: Path) -> Iterator[dict[str, Any]]:
    for split in SPLITS:
        path = directory / f"{split}.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)
    for path in sorted(directory.glob("*/*.result.json")):
        yield json.loads(path.read_text(encoding="utf-8"))


def base_cost(raw: dict[str, Any], pdf: Path, sidecar: Path, fees: Decimal) -> Decimal | None:
    apply_cost_sidecar(raw, sidecar)
    cost = next((stat.value for stat in build_cost_stats(raw) if stat.name == "cost_usd"), None)
    if cost is None:
        return None
    from pypdf import PdfReader

    # The provider's billed page count can differ from the length of the source PDF.
    with PdfReader(pdf) as reader:
        price = Decimal(str(cost)) / len(reader.pages) - fees
    # Allow binary rounding error when the entire charge is an optional fee.
    if not price.is_finite() or price < Decimal("-1e-10"):
        raise ValueError(f"Invalid base cost for {pdf}: {price}")
    return max(price, Decimal(0))


def score_documents(directory: Path, data: Path, fees: Decimal) -> dict[str, Document]:
    references = {
        f"{split}/{path.name.removesuffix('.test.json')}": path.with_suffix("").with_suffix(".pdf")
        for split in SPLITS
        for path in (data / split).glob("*.test.json")
    }
    evaluator = ExtractEvaluator()
    docs: dict[str, Document] = {}
    for record in predictions(directory):
        result = InferenceResult.model_validate(record)
        key = result.request.example_id
        if key not in references or key in docs or record["output"]["example_id"] != key:
            raise ValueError(f"Unknown, duplicate or inconsistent document ID: {key}")
        if result.pipeline_name != directory.name or record["output"]["pipeline_name"] != directory.name:
            raise ValueError(f"Expected pipeline {directory.name} for {key}")
        pdf = references[key]
        case = load_extract_test_case(pdf.with_suffix(".test.json"), pdf)
        metrics = {m.metric_name: m for m in evaluator.compute_metrics(result, case).metrics}
        docs[key] = Document(
            scores={name: metrics[f"extract_unified_{name}@30m"].value for name in QUALITY.values()},
            confidence=metrics.get(f"{CONFIDENCE_SIGNAL_COVERAGE}@30m"),
            cost_per_page=base_cost(result.raw_output, pdf, directory / f"{key}.cost.json", fees),
            latency_ms=result.latency_in_ms,
        )

    # A repaired prediction supersedes its failure history. Otherwise use the
    # last receipt for the document, which includes cumulative attempt costs.
    errors = directory / "_errors.json"
    failures: dict[str, dict[str, Any]] = {}
    if errors.exists():
        for entry in json.loads(errors.read_text(encoding="utf-8")):
            key = entry.get("example_id")
            if key is None:
                continue
            if key not in references:
                raise ValueError(f"Unknown failure ID: {key}")
            if key not in docs:
                failures[key] = entry
    for key, failure in failures.items():
        elapsed = failure.get("latency_ms")
        if elapsed is not None and (not math.isfinite(elapsed) or elapsed < 0 or isinstance(elapsed, bool)):
            raise ValueError(f"Invalid failure latency for {key}")
        price = base_cost(failure, references[key], directory / f"{key}.cost.json", fees)
        docs[key] = Document({}, None, price, elapsed)
    missing = references.keys() - docs.keys()
    if len(missing) > 0:
        raise ValueError(f"Missing result or failure for {len(missing)} documents, including {min(missing)}")
    return docs


def aggregate(docs: Mapping[str, Document]) -> dict[str, str]:
    row: dict[str, str] = {}
    for split in [*SPLITS, ""]:
        group = [doc for key, doc in docs.items() if split == "" or key.startswith(f"{split}/")]
        suffix = f"_{split.title()}" if split != "" else ""
        for prefix, metric in QUALITY.items():
            if split == "" and prefix in ("P", "R"):
                continue
            column = prefix + suffix if prefix != "" else split.title() or "Overall"
            score = mean(doc.scores.get(metric, 0.0) for doc in group)
            row[column] = str(100 * score)

        prices = [doc.cost_per_page for doc in group if doc.cost_per_page is not None]
        row["Cost" + (suffix or "_Per_Page")] = str(float(mean(prices))) if len(prices) > 0 else ""
        if split != "":
            times = [Decimal(str(doc.latency_ms)) for doc in group if doc.latency_ms is not None]
            row["Latency_S_Per_Doc" + suffix] = str(float(mean(times) / 1000)) if len(times) > 0 else ""
        confidence = pooled_leaderboard_confidence(
            (doc.confidence, doc.latency_ms) for doc in group if doc.confidence is not None
        )
        coverage = confidence.get("Confidence_Coverage", 0)
        if split == "":
            row["Confidence_Coverage"] = str(coverage) if coverage > 0 else ""
        augrc = confidence.get("Confidence_AUGRC")
        row["Confidence_AUGRC" + suffix] = str(augrc) if coverage > 0 and augrc is not None else ""
    return row


def matches_published(value: str, published: str) -> bool:
    """Compare legacy rows at the decimal precision they actually publish."""
    if value == "" or published == "":
        return value == published
    if float(value) == float(published):
        return True
    places = len(published.partition(".")[2])
    return format(float(value), f".{places}f") == published


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="One results/<pipeline> or output/<pipeline> directory")
    parser.add_argument("--data-dir", type=Path, default=Path("data-v1.2"), help="Downloaded v1.2 references")
    parser.add_argument("--provider")
    parser.add_argument("--category")
    parser.add_argument("--reasoning")
    parser.add_argument("--hidden", action="store_true")
    parser.add_argument("--grounding-fee", type=Decimal, help="Additional grounding USD/page included in saved cost")
    parser.add_argument("--confidence-fee", type=Decimal, help="Additional confidence USD/page included in saved cost")
    parser.add_argument("--header", action="store_true", help="Include the CSV header")
    parser.add_argument("--check", action="store_true", help="Fail if the generated row differs from leaderboard.csv")
    args = parser.parse_args(argv)
    manifest = read_manifest(args.data_dir)
    if manifest is None or manifest.get("revision") != REVISION or not is_dataset_ready(args.data_dir):
        parser.error(f"Use extract-bench download --data_dir={args.data_dir} --revision={REVISION}")
    pipeline = args.results.resolve().name
    with LEADERBOARD.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        previous = next((r for r in reader if r["Pipeline"] == pipeline), {})
        fields = reader.fieldnames
    assert fields is not None
    if args.check and len(previous) == 0:
        parser.error(f"No row for {pipeline} in leaderboard.csv")
    row = {
        "Pipeline": pipeline,
        "Provider": args.provider if args.provider is not None else previous.get("Provider", ""),
        "Category": args.category if args.category is not None else previous.get("Category", ""),
        "Reasoning": args.reasoning if args.reasoning is not None else previous.get("Reasoning", ""),
        "include_in_rankings": "false" if args.hidden else previous.get("include_in_rankings", "true"),
    }
    if row["Provider"] == "" or row["Category"] == "":
        parser.error("New pipelines require --provider and --category")
    fees = Decimal(0)
    for name, fee in (("Grounding", args.grounding_fee), ("Confidence", args.confidence_fee)):
        column = f"{name}_Added_Cost_Per_Page"
        row[column] = str(fee) if fee is not None else previous.get(column, "")
        amount = Decimal(row[column] or "0")
        if not amount.is_finite() or amount < 0:
            parser.error(f"Invalid {column}")
        fees += amount
    docs = score_documents(args.results.resolve(), args.data_dir, fees)
    metrics = aggregate(docs)
    row.update(metrics)
    if row.keys() != set(fields):
        raise ValueError("Generated columns do not match leaderboard.csv")
    if args.check:
        diffs = [
            f"{key}: {previous[key]!r} -> {row[key]!r}"
            for key in fields
            if row[key] != previous[key] and (key not in metrics or not matches_published(row[key], previous[key]))
        ]
        if len(diffs) > 0:
            raise SystemExit("\n".join(diffs))
        return
    writer = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator="\n")
    if args.header:
        writer.writeheader()
    writer.writerow(row)


if __name__ == "__main__":
    main()
