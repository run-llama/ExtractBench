import csv
import json
import runpy
from pathlib import Path

import pytest

from extract_bench.data.download import DATASET_REPO, MANIFEST_NAME


@pytest.fixture
def submission(tmp_path):
    script = runpy.run_path(str(Path(__file__).parents[1] / "scripts/leaderboard_row.py"))
    results = tmp_path / "sample"
    results.mkdir()
    data = tmp_path / "data"
    splits = {"short": 2, "medium": 1, "long": 1}
    bbox = [0.1, 0.1, 0.2, 0.1]
    reference = {
        "data_schema": {"type": "object", "properties": {"code": {"type": "string"}}},
        "expected_output": {"code": "ABC"},
        "_field_rules": {"code": {"evidence": [{"page": 1, "bbox": bbox, "value": "ABC"}]}},
    }
    for split, count in splits.items():
        (data / split).mkdir(parents=True)
        for i in range(count):
            (data / split / f"{i}.pdf").touch()
            (data / split / f"{i}.test.json").write_text(json.dumps(reference), encoding="utf-8")
    manifest = {"repo": DATASET_REPO, "revision": script["REVISION"], "test": False, "per_split": splits}
    (data / MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")

    def result(key, ms, value):
        return {
            "pipeline_name": results.name,
            "product_type": "extract",
            "request": {"example_id": key, "source_file_path": f"{key}.pdf", "product_type": "extract"},
            "output": {
                "example_id": key,
                "pipeline_name": results.name,
                "task_type": "extract",
                "extracted_data": {"code": value},
                "field_citations": [{"field_path": "code", "page": 1, "bbox": bbox, "confidence": 0}],
            },
            "raw_output": {},
            "started_at": "2026-01-01T00:00:00",
            "completed_at": "2026-01-01T00:00:01",
            "latency_in_ms": ms,
        }

    records = [result("short/0", 1000, "ABC"), result("medium/0", 2000, "XYZ"), result("long/0", 1800001, "ABC")]
    errors = [{"example_id": "short/0", "latency_ms": 99999}, {"example_id": "short/1", "latency_ms": 3000}]
    (results / "_errors.json").write_text(json.dumps(errors), encoding="utf-8")
    args = [str(results), "--data-dir", str(data), "--provider", "Model, Inc.", "--category", "API"]
    return script["main"], args, results, records


def test_one_row_pools_by_public_id_and_keeps_failures_and_late_results(submission, capsys):
    main, args, results, records = submission
    (results / "short.jsonl").write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    main([*args, "--header"])
    generated = capsys.readouterr().out
    (row,) = csv.DictReader(generated.splitlines())
    assert row["Provider"] == "Model, Inc."
    assert row["Overall"] == row["Word_Grounding"] == row["Page_Grounding"] == "25.0"
    assert row["Short"] == row["P_Short"] == row["R_Short"] == "50.0"
    assert row["Long"] == "0.0"
    assert row["Latency_S_Per_Doc_Short"] == "2.0"
    assert row["Latency_S_Per_Doc_Long"] == "1800.001"
    assert row["Cost_Per_Page"] == ""
    assert row["Confidence_Coverage"] == "100.0"
    assert row["Confidence_AUGRC"] == "0.375"
    assert row["Confidence_AUGRC_Long"] == ""

    # A second submission needs only the prior CSV, never the other pipelines' predictions.
    board = results.parent / "leaderboard.csv"
    board.write_text(generated, encoding="utf-8")
    main.__globals__["LEADERBOARD"] = board
    main([*args[:3], "--check"])
    records[0]["latency_in_ms"] += 1
    (results / "short.jsonl").write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    with pytest.raises(SystemExit, match="Latency_S_Per_Doc_Short"):
        main([*args[:3], "--check"])


def test_runner_sidecars_override_costs_and_source_pages_determine_weight(submission, capsys):
    pdf = pytest.importorskip("pypdf")
    main, args, results, records = submission
    for record in records:
        key = record["request"]["example_id"]
        record["raw_output"] = {"cost_usd": 9, "num_pages": 99}
        (results / key).parent.mkdir(exist_ok=True)
        (results / f"{key}.result.json").write_text(json.dumps(record), encoding="utf-8")
    for key, pages, price in [("short/0", 1, 1), ("short/1", 1, 3), ("medium/0", 2, 2), ("long/0", 3, None)]:
        writer = pdf.PdfWriter()
        for _ in range(pages):
            writer.add_blank_page(width=100, height=100)
        writer.write(results.parent / "data" / f"{key}.pdf")
        bill = {"known_cost_usd": price, "cost_complete": price is not None}
        (results / f"{key}.cost.json").write_text(json.dumps(bill), encoding="utf-8")
    main([*args, "--grounding-fee", "0.1", "--header"])
    (row,) = csv.DictReader(capsys.readouterr().out.splitlines())
    assert row["Cost_Short"] == "1.9"
    assert row["Cost_Medium"] == "0.9"
    assert row["Cost_Long"] == ""
    assert float(row["Cost_Per_Page"]) == 47 / 30


@pytest.mark.parametrize("problem", ["duplicate", "missing", "wrong pipeline"])
def test_invalid_submission_cannot_emit_a_row(submission, capsys, problem):
    main, args, results, records = submission
    if problem == "duplicate":
        records.append(records[0])
    elif problem == "missing":
        records.pop()
    else:
        records[0]["pipeline_name"] = "another"
    (results / "short.jsonl").write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
    with pytest.raises(ValueError, match=r"duplicate|Missing result|Expected pipeline"):
        main(args)
    assert capsys.readouterr().out == ""


def test_unpriced_vllm_defaults_stay_blank_but_explicit_charges_count(submission, capsys):
    pdf = pytest.importorskip("pypdf")
    main, args, results, records = submission
    results = results.rename(results.with_name("sample_vllm_extract"))
    for record in records:
        record["pipeline_name"] = record["output"]["pipeline_name"] = results.name
        record["raw_output"] = {"cost_usd": 0}
        writer = pdf.PdfWriter()
        writer.add_blank_page(width=100, height=100)
        writer.write(results.parent / "data" / (record["request"]["example_id"] + ".pdf"))

    def generate():
        (results / "short.jsonl").write_text("\n".join(map(json.dumps, records)), encoding="utf-8")
        main([str(results), *args[1:], "--header"])
        (row,) = csv.DictReader(capsys.readouterr().out.splitlines())
        return row

    row = generate()
    assert row["Cost_Per_Page"] == row["Cost_Short"] == row["Cost_Medium"] == row["Cost_Long"] == ""
    records[0]["raw_output"]["cost_usd"] = 0.03
    priced = generate()
    assert priced["Cost_Per_Page"] == "0.01"
    assert priced["Cost_Long"] == "0.0"
