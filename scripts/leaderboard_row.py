# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "llama-extract-bench @ git+https://github.com/run-llama/ExtractBench.git@09a83a2f010123c9f4b34d89520a625f2c1b8308",
#   "pypdf[crypto]>=7.4.2",
# ]
# ///
"""Write leaderboard CSV rows for one saved ExtractBench v1.2 or Pro pipeline."""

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
from extract_bench.data.pro_names import LEGACY_PRO_SPLITS, PRO_SPLITS, translate_identity
from extract_bench.evaluation.evaluators.extract import ExtractEvaluator
from extract_bench.evaluation.metrics.extract.confidence_scoped.summary import pooled_leaderboard_confidence
from extract_bench.evaluation.score_case import load_extract_test_case
from extract_bench.evaluation.scoring_windows import CONFIDENCE_SIGNAL_COVERAGE, SCORING_WINDOWS_MS
from extract_bench.evaluation.stats import apply_cost_sidecar, build_cost_stats
from extract_bench.schemas.evaluation import MetricValue
from extract_bench.schemas.pipeline_io import InferenceResult

REVISION = "d56cdd69b8baa247d18b6db592309cdb7e3dadfd"
PRO_REVISION = "fdf734a4d241a011bb262948b90cd7fbdf9d9ed7"
LEADERBOARD = Path(__file__).resolve().parents[1] / "leaderboard.csv"
QUALITY = {
    "Value_F1": "value_f1",
    "Value_Precision": "value_precision",
    "Value_Recall": "value_recall",
    "Word_Grounding": "grounded_f1",
    "Page_Grounding": "page_f1",
}


@dataclass
class Document:
    scores: dict[str, float]
    confidence: MetricValue | None
    cost_per_page: Decimal | None
    latency_ms: float | None
    groundable: bool
    missing: bool = False


def predictions(directory: Path, splits: Sequence[str]) -> Iterator[dict[str, Any]]:
    for split in splits:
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


def score_documents(
    directory: Path,
    data: Path,
    fees: Decimal,
    *,
    pro: bool,
    missing_as_failures: bool,
) -> dict[str, Document]:
    splits = PRO_SPLITS if pro else SPLITS
    references = {
        f"{split}/{path.name.removesuffix('.test.json')}": path.with_suffix("").with_suffix(".pdf")
        for split in splits
        for path in (data / split).glob("*.test.json")
    }
    evaluator = ExtractEvaluator()
    docs: dict[str, Document] = {}
    for saved in predictions(directory, (*splits, *LEGACY_PRO_SPLITS) if pro else splits):
        record = translate_identity(saved) if pro else saved
        result = InferenceResult.model_validate(record)
        key = result.request.example_id
        if key not in references or key in docs or record["output"]["example_id"] != key:
            raise ValueError(f"Unknown, duplicate or inconsistent document ID: {key}")
        if result.pipeline_name != directory.name or record["output"]["pipeline_name"] != directory.name:
            raise ValueError(f"Expected pipeline {directory.name} for {key}")
        pdf = references[key]
        case = load_extract_test_case(pdf.with_suffix(".test.json"), pdf)
        metrics = {m.metric_name: m for m in evaluator.compute_metrics(result, case).metrics}
        groundable = not pro or "extract_unified_grounded_f1" in metrics
        scores = {
            f"{name}@{window}": metrics[f"extract_unified_{name}@{window}"].value
            for name in QUALITY.values()
            if groundable or name.startswith("value_")
            for window in SCORING_WINDOWS_MS
        }
        sidecar = directory / (saved["request"]["example_id"] + ".cost.json")
        docs[key] = Document(
            scores=scores,
            groundable=groundable,
            confidence=metrics.get(f"{CONFIDENCE_SIGNAL_COVERAGE}@3h"),
            cost_per_page=base_cost(result.raw_output, pdf, sidecar, fees),
            latency_ms=result.latency_in_ms,
        )

    # A repaired prediction supersedes its failure history. Otherwise use the
    # last receipt for the document, which includes cumulative attempt costs.
    errors = directory / "_errors.json"
    failures: dict[str, dict[str, Any]] = {}
    if errors.exists():
        for entry in json.loads(errors.read_text(encoding="utf-8")):
            failure_id = (translate_identity(entry) if pro else entry).get("example_id")
            if failure_id is None:
                continue
            if failure_id not in references:
                raise ValueError(f"Unknown failure ID: {failure_id}")
            if failure_id not in docs:
                failures[failure_id] = entry
    missing = references.keys() - docs.keys() - failures.keys()
    if len(missing) > 0:
        if not missing_as_failures or len(docs) == 0:
            raise ValueError(f"Missing result or failure for {len(missing)} documents, including {min(missing)}")
        print(f"Scoring {len(missing)} missing documents as failures", file=sys.stderr)
        failures.update({key: {"example_id": key} for key in missing})
    for key, failure in failures.items():
        elapsed = failure.get("latency_ms")
        if elapsed is not None and (not math.isfinite(elapsed) or elapsed < 0 or isinstance(elapsed, bool)):
            raise ValueError(f"Invalid failure latency for {key}")
        pdf = references[key]
        groundable = True
        if pro:
            # Failed extractions have no evaluator metrics to indicate eligibility.
            case = load_extract_test_case(pdf.with_suffix(".test.json"), pdf)
            groundable = any(e.bbox is not None for rule in case.get_extract_field_rules() for e in rule.evidence or ())
        sidecar = directory / (failure["example_id"] + ".cost.json")
        price = base_cost(failure, pdf, sidecar, fees)
        docs[key] = Document({}, None, price, elapsed, groundable, missing=key in missing and not sidecar.exists())
    # vLLM defaults to zero token rates when GPU pricing is unavailable.
    # Preserve individual zero charges when the run also has priced documents.
    if directory.name.endswith("_vllm_extract") and all(doc.cost_per_page in (None, 0) for doc in docs.values()):
        for doc in docs.values():
            doc.cost_per_page = None
    return docs


def measurements(group: Sequence[Document], *, pro: bool) -> tuple[str, str, dict[str, float]]:
    prices = [doc.cost_per_page for doc in group if doc.cost_per_page is not None]
    times = [Decimal(str(doc.latency_ms)) for doc in group if doc.latency_ms is not None]
    # Legacy Pro archives priced only recorded attempts. A receipt with
    # incomplete billing still makes the price unknown for the whole group.
    attempts = sum(not doc.missing for doc in group)
    price = str(float(mean(prices))) if len(prices) > 0 and (not pro or len(prices) == attempts) else ""
    latency = str(float(mean(times) / 1000)) if len(times) > 0 and (not pro or len(times) == len(group)) else ""
    confidence = pooled_leaderboard_confidence(
        (doc.confidence, doc.latency_ms) for doc in group if doc.confidence is not None
    )
    return price, latency, confidence


def pro_rows(docs: Mapping[str, Document]) -> Iterator[dict[str, str]]:
    for challenge in ("all", *PRO_SPLITS):
        group = [doc for key, doc in docs.items() if challenge == "all" or key.startswith(f"{challenge}/")]
        grounded = [doc for doc in group if doc.groundable]
        price, latency, confidence = measurements(group, pro=True)
        row = {
            "Challenge": challenge,
            "Documents": str(len(group)),
            "Grounding_Documents": str(len(grounded)),
            "Cost_Per_Page": price,
            "Latency_S_Per_Doc": latency,
        }
        for window in SCORING_WINDOWS_MS:
            suffix = f"@{window}"
            perfect = sum(doc.scores.get("value_f1" + suffix) == 1 for doc in group)
            row["Perfect_Documents" + suffix] = str(100 * perfect / len(group))
            for column, metric in QUALITY.items():
                cohort = group if metric.startswith("value_") else grounded
                scores = [doc.scores.get(metric + suffix, 0.0) for doc in cohort]
                row[column + suffix] = str(100 * mean(scores)) if len(scores) > 0 else ""
            coverage = confidence.get("Confidence_Coverage" + suffix, 0)
            for field in ("Confidence_Coverage", "Confidence_AUGRC"):
                row[field + suffix] = str(confidence.get(field + suffix, "")) if coverage > 0 else ""
        yield row


def aggregate(docs: Mapping[str, Document]) -> dict[str, str]:
    row: dict[str, str] = {}
    for split in [*SPLITS, ""]:
        group = [doc for key, doc in docs.items() if split == "" or key.startswith(f"{split}/")]
        suffix = f"_{split.title()}" if split != "" else ""
        for name, metric in QUALITY.items():
            prefix = {"Value_F1": "", "Value_Precision": "P", "Value_Recall": "R"}.get(name, name)
            if split == "" and prefix in ("P", "R"):
                continue
            column = prefix + suffix if prefix != "" else split.title() or "Overall"
            score = mean(doc.scores.get(metric + "@30m", 0.0) for doc in group)
            row[column] = str(100 * score)

        price, latency, confidence = measurements(group, pro=False)
        row["Cost" + (suffix or "_Per_Page")] = price
        if split != "":
            row["Latency_S_Per_Doc" + suffix] = latency
        coverage = confidence.get("Confidence_Coverage", 0)
        if split == "":
            row["Confidence_Coverage"] = str(coverage) if coverage > 0 else ""
        augrc = confidence.get("Confidence_AUGRC")
        row["Confidence_AUGRC" + suffix] = str(augrc) if coverage > 0 and augrc is not None else ""
    return row


def main(argv: Sequence[str] | None = None, *, pro: bool = False) -> None:
    dataset = "pro" if pro else "extractbench"
    description = "Write seven Pro rows" if pro else "Write one ExtractBench v1.2 row"
    parser = argparse.ArgumentParser(description=f"{description} for one saved pipeline.")
    parser.add_argument("results", type=Path, help="One results/<pipeline> or output/<pipeline> directory")
    parser.add_argument("--data-dir", type=Path, help="Downloaded references (default: data-v1.2 or data-pro)")
    if pro:
        parser.add_argument(
            "--missing-as-failures",
            action="store_true",
            help="Score absent legacy Pro predictions as failures",
        )
    parser.add_argument("--provider")
    parser.add_argument("--category")
    parser.add_argument("--reasoning")
    parser.add_argument("--hidden", action="store_true")
    parser.add_argument("--grounding-fee", type=Decimal, help="Additional grounding USD/page included in saved cost")
    parser.add_argument("--confidence-fee", type=Decimal, help="Additional confidence USD/page included in saved cost")
    parser.add_argument("--header", action="store_true", help="Include the CSV header")
    parser.add_argument("--check", action="store_true", help="Fail if the generated rows differ from the leaderboard")
    args = parser.parse_args(argv)
    data = args.data_dir if args.data_dir is not None else Path("data-pro" if pro else "data-v1.2")
    revision = PRO_REVISION if pro else REVISION
    manifest = read_manifest(data)
    if manifest is None or manifest.get("revision") != revision or not is_dataset_ready(data, dataset=dataset):
        parser.error(f"Use extract-bench download --dataset={dataset} --data_dir={data} --revision={revision}")
    pipeline = args.results.resolve().name
    board = LEADERBOARD.with_name("leaderboard-pro.csv") if pro else LEADERBOARD
    with board.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        existing = [r for r in reader if r["Pipeline"] == pipeline]
        fields = reader.fieldnames
    assert fields is not None
    previous = next((r for r in existing if r.get("Challenge", "all") == "all"), {})
    if args.check and len(previous) == 0:
        parser.error(f"No row for {pipeline} in {board.name}")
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
    docs = score_documents(
        args.results.resolve(),
        data,
        fees,
        pro=pro,
        missing_as_failures=pro and args.missing_as_failures,
    )
    rows = [row | scores for scores in pro_rows(docs)] if pro else [row | aggregate(docs)]
    if any(r.keys() != set(fields) for r in rows):
        raise ValueError(f"Generated columns do not match {board.name}")
    if args.check:
        saved = {r.get("Challenge", "all"): r for r in existing}
        if len(existing) != len(rows) or set(saved) != {r.get("Challenge", "all") for r in rows}:
            raise SystemExit(f"Missing or duplicate rows for {pipeline}")
        diffs = []
        for generated in rows:
            challenge = generated.get("Challenge", "all")
            for key in fields:
                old = saved[challenge][key]
                if old != generated[key]:
                    diffs.append(f"{challenge} {key}: {old!r} -> {generated[key]!r}")
        if len(diffs) > 0:
            raise SystemExit("\n".join(diffs))
        return
    writer = csv.DictWriter(sys.stdout, fieldnames=fields, lineterminator="\n")
    if args.header:
        writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
