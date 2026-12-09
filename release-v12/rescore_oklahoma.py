"""Complete the Oklahoma assignment and replace its entry in a v1.2 replay cache.

Run `uv run python release-v12/rescore_oklahoma.py <document-cache-directory>`,
then `uv run python release-v12/public_replay.py average <document-cache-directory>`.
"""

import gzip
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from extract_bench.evaluation.evaluators.extract import prepare_extract_scoring_inputs
from extract_bench.evaluation.metrics.extract import unified_evidence_metric
from extract_bench.evaluation.score_case import load_extract_test_case
from extract_bench.schemas.extract_output import FieldCitation

from public_replay import METRICS, PIN, RESULTS, ROOT, SCORER, fetch

PIPELINE = "parseur_extract_v3_vision"
CASE = "long/real_oklahoma_unclaimed_2024"


def main(directory: Path) -> None:
    (cache,) = directory.rglob(f"{PIPELINE}--long.json.gz")
    with gzip.open(cache, "rt", encoding="utf-8") as stream:
        packet = json.load(stream)
    assert (packet["scorer"], packet["references"], packet["submissions"]) == (SCORER, PIN, RESULTS)
    cached = packet["documents"][CASE]
    pins = json.loads((ROOT / "release-inputs.json").read_text(encoding="utf-8"))
    archive = f"results/{PIPELINE}/long.jsonl"
    predictions = fetch("ExtractBench-results", RESULTS, archive, pins["results"][archive])
    references = fetch("ExtractBench", PIN, "long.jsonl", pins["references"]["long"])
    with predictions.open("rb") as stream:
        (prediction_line,) = (line for line in stream if json.loads(line)["request"]["example_id"] == CASE)
    with references.open("rb") as stream:
        (reference_line,) = (line for line in stream if json.loads(line)["id"] == CASE)
    assert cached["source"] == [hashlib.sha256(line.rstrip(b"\r\n")).hexdigest()
                                for line in (reference_line, prediction_line)]
    prediction = json.loads(prediction_line)
    reference = json.loads(reference_line)
    assert prediction["pipeline_name"] == PIPELINE and cached["ms"] == prediction["latency_in_ms"]
    with TemporaryDirectory() as scratch:
        sidecar = Path(scratch) / "oklahoma.test.json"
        data = {key: json.loads(reference[key]) for key in ("expected_output", "data_schema", "_identity_hints")}
        data["_field_rules"] = json.loads(reference["field_rules"])
        sidecar.write_text(json.dumps(data), encoding="utf-8")
        case = load_extract_test_case(sidecar, source_file=Path(reference["pdf"]))
    output = prediction["output"]
    inputs = prepare_extract_scoring_inputs(
        case, output["extracted_data"], [FieldCitation.model_validate(c) for c in output["field_citations"]],
    )
    # Exact-row peeling leaves 15,845 × 15,494 pairs. Allow the native dense assignment to finish.
    unified_evidence_metric._GROUNDED_MAX_CELLS = 250_000_000
    metrics = inputs.compute_unified_metrics(None)
    counts = next(m.metadata for m in metrics if m.metric_name == "extract_unified_value_f1")
    assert not counts["value_incomplete"] and not counts["grounded_incomplete"]
    cached["scores"] = {m.metric_name.removeprefix("extract_unified_"): m.value for m in metrics
                        if m.metric_name.removeprefix("extract_unified_") in METRICS}
    assert set(cached["scores"]) == set(METRICS)
    cached["assignment_pair_budget"] = unified_evidence_metric._GROUNDED_MAX_CELLS
    tmp = cache.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as stream:
        json.dump(packet, stream, separators=(",", ":"))
    tmp.replace(cache)
    print(json.dumps({"scores": cached["scores"], "counts": counts}))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
