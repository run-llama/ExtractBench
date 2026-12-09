"""Reproduce the ExtractBench v1.2 leaderboard from the public saved submissions."""

import csv
import hashlib
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean

from extract_bench.evaluation.evaluators.extract import prepare_extract_scoring_inputs
from extract_bench.evaluation.metrics.extract.confidence_scoped.summary import (
    _confidence_signal_coverage_metric,
    pooled_leaderboard_confidence,
)
from extract_bench.evaluation.score_case import load_extract_test_case
from extract_bench.evaluation.scoring_windows import windowed_metrics
from extract_bench.schemas.extract_output import FieldCitation

PIN = "950b6131fad4e1dd3f5c931fb855d1c27cf0edf7"
RESULTS = "db061706e246b7fcdbc46cb6facabdfdbcf57eb0"
ROOT = Path(__file__).resolve().parent
WORK = Path(os.environ.get("REPLAY_DIR", "replay-cache"))
SPLITS = {"short": 252, "medium": 98, "long": 20}
METRICS = ("value_f1", "value_precision", "value_recall", "grounded_f1", "page_f1")
UNTIMED = {"kynex_gpt_5_5", "kynex_gpt_6_1_sol"}
logging.disable(logging.WARNING)


def fetch(repo: str, revision: str, name: str, digest: str) -> Path:
    path = WORK / repo / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        tmp = path.with_suffix(".part")
        url = f"https://huggingface.co/datasets/llamaindex/{repo}/resolve/{revision}/{name}?download=true"
        subprocess.run(["curl", "-fLsS", "--retry", "5", "--retry-all-errors", "--max-time", "300",
                        "-o", str(tmp), url], check=True, timeout=1800)
        tmp.replace(path)
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    assert actual == digest, (path, actual, digest)
    return path


def score(row: dict, pins: dict) -> dict:
    pipeline = row["Pipeline"]
    collect_confidence = row["Confidence_Coverage"] != ""
    all_rows = []
    all_conf = []
    update = {}
    stats = {}
    for split, total in SPLITS.items():
        reference = fetch("ExtractBench", PIN, f"{split}.jsonl", pins["references"][split])
        archive = f"results/{pipeline}/{split}.jsonl"
        predictions = fetch("ExtractBench-results", RESULTS, archive, pins["results"][archive])
        refs = {}
        with reference.open(encoding="utf-8") as stream:
            for line in stream:
                doc = json.loads(line)
                case = doc["id"]
                stem = Path(doc["pdf"]).stem
                assert case == f"{split}/{stem}" and case not in refs, case
                path = WORK / "sidecars" / split / f"{stem}.test.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    data = {key: json.loads(doc[key]) for key in ("data_schema", "expected_output", "_identity_hints")}
                    data["_field_rules"] = json.loads(doc["field_rules"])
                    path.write_text(json.dumps(data), encoding="utf-8")
                refs[case] = (path, Path(doc["pdf"]))
        assert len(refs) == total
        rows = []
        seen = set()
        conf = []
        failed = late = untimed = 0
        with predictions.open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                key = record["request"]["example_id"]
                assert record["pipeline_name"] == pipeline and key in refs and key not in seen, key
                seen.add(key)
                output = record.get("output") or {}
                if output.get("extracted_data") is None:
                    failed += 1
                    continue
                latency = record.get("latency_in_ms")
                if latency is None:
                    assert pipeline in UNTIMED, (pipeline, key)
                    untimed += 1
                elif latency > 1800000:
                    late += 1
                reference_path, pdf = refs[key]
                case = load_extract_test_case(reference_path, source_file=pdf)
                citations = [FieldCitation.model_validate(c) for c in output.get("field_citations") or []]
                inputs = prepare_extract_scoring_inputs(case, output["extracted_data"], citations)
                cells = [] if collect_confidence else None
                native = inputs.compute_unified_metrics(cells)
                timed = windowed_metrics(native, latency) if latency is not None else native
                values = {m.metric_name.removeprefix("extract_unified_"): m.value for m in timed
                          if m.metric_name.removeprefix("extract_unified_") in METRICS}
                assert "value_f1" in values, (pipeline, key)
                rows.append(values)
                if collect_confidence:
                    signal = _confidence_signal_coverage_metric(
                        inputs.extracted_data, inputs.field_citations, cells, inputs.expected_output, inputs.data_schema,
                    )
                    conf.append((signal, latency))
        missing = total - len(seen)
        rows.extend(dict.fromkeys(METRICS, 0.) for _ in range(missing + failed))
        assert len(rows) == total
        stats[split] = dict(bank=total, saved=len(seen), failed=failed, late=late, untimed=untimed)
        all_rows.extend(rows)
        all_conf.extend(conf)
        update.update(aggregate(split.title(), rows, conf, row))
        print(pipeline, split, stats[split], flush=True)
    update.update(aggregate("Overall", all_rows, all_conf, row))
    return {"pipeline": pipeline, "stats": stats, "update": update}


def aggregate(label: str, rows: list, confidence: list, source: dict) -> dict:
    columns = {label: "value_f1", "Word_Grounding": "grounded_f1", "Page_Grounding": "page_f1"}
    if label != "Overall":
        columns = {label: "value_f1", f"P_{label}": "value_precision", f"R_{label}": "value_recall",
                   f"Word_Grounding_{label}": "grounded_f1", f"Page_Grounding_{label}": "page_f1"}
    result = {}
    for column, metric in columns.items():
        values = [r[metric] for r in rows if metric in r]
        result[column] = f"{100 * mean(values):.2f}" if values else ""
    if len(confidence) > 0:
        pooled = pooled_leaderboard_confidence(confidence)
        for key in ("Confidence_Coverage", "Confidence_AUGRC"):
            col = key if label == "Overall" else f"{key}_{label}"
            if source.get(col, "") != "":
                result[col] = f"{pooled[key]:.2f}" if key == "Confidence_Coverage" else f"{pooled[key]:.12f}"
    return result


def main() -> None:
    with Path("leaderboard.csv").open(encoding="utf-8", newline="") as stream:
        board = list(csv.DictReader(stream))
    assert len(board) == len({r["Pipeline"] for r in board}) == 73
    destination = Path("scored")
    destination.mkdir(exist_ok=True)
    pins = json.loads((ROOT / "release-inputs.json").read_text(encoding="utf-8"))
    if sys.argv[1] != "assemble":
        shard = int(sys.argv[1])
        for row in board[shard::int(sys.argv[2])]:
            result = score(row, pins)
            (destination / (row["Pipeline"] + ".json")).write_text(json.dumps(result), encoding="utf-8")
        return
    results = {v["pipeline"]: v for p in destination.rglob("*.json") if (v := json.loads(p.read_bytes()))}
    assert results.keys() == {r["Pipeline"] for r in board}
    assert sum(s["saved"] for r in results.values() for s in r["stats"].values()) == 26339
    assert sum(s["untimed"] for r in results.values() for s in r["stats"].values()) == 740
    for row in board:
        row.update(results[row["Pipeline"]]["update"])
    with Path("leaderboard.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(board[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(board)
    subprocess.run([sys.executable, "scripts/update_readme.py"], check=True)
    subprocess.run([sys.executable, "scripts/update_readme.py", "--check"], check=True)


if __name__ == "__main__":
    main()
