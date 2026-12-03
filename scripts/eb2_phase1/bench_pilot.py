"""Benchmark ExtractBench-2 Phase 1a pilot across LlamaExtract modes & Claude models.

Caches per-document predictions under ``--out/<model>/<doc_id>.pred.json``,
scores every prediction with ExtractBench-2 Phase 0 decomposed metrics
(``include_eb2_diagnostics=True``), prints a leaderboard + slice breakdown
(modality, language, page_band, source_kind), and dumps a string-drift audit
showing top string-vs-string mismatches.

Usage:
    uv run --directory ~/ExtractBench --with llama-cloud==2.5.0 --with anthropic --with pymupdf \\
        python scripts/eb2_phase1/bench_pilot.py \\
        --dir ~/ExtractBench/eb2_phase1a \\
        --out ~/ExtractBench/eb2_phase1a_results \\
        --models llama_ce,llama_agentic,llama_agentic_plus,claude_haiku,claude_sonnet \\
        --workers 6
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from extract_bench.evaluation.score_case import load_extract_test_case, score_extract_prediction


def _load_key(name: str) -> str | None:
    if os.environ.get(name):
        return os.environ[name]
    for p in [Path(".env"), Path("/Users/loganmarkewich/experimental/ocria/.env")]:
        if p.exists():
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                s = line.strip()
                if s.startswith(f"{name}="):
                    val = s.split("=", 1)[1].strip().strip('"').strip("'")
                    if val:
                        return val
    return None


def _run_llama_extract(doc_path: Path, data_schema: dict[str, Any], tier: str, parse_tier: str, api_key: str) -> dict[str, Any]:
    from llama_cloud import LlamaCloud

    client = LlamaCloud(api_key=api_key)
    uploaded = client.files.create(file=doc_path, purpose="extract")
    config: dict[str, Any] = {
        "data_schema": data_schema,
        "tier": tier,
        "parse_tier": parse_tier,
        "cite_sources": False,
        "confidence_scores": False,
    }
    job = client.extract.run(
        file_input=uploaded.id,
        configuration=config,
        polling_interval=2.0,
        max_interval=5.0,
        polling_timeout=600.0,
    )
    res = getattr(job, "extract_result", None)
    if isinstance(res, dict):
        return res
    if hasattr(res, "model_dump"):
        return res.model_dump()
    return {}


def _extract_json_from_text(text: str) -> dict[str, Any]:
    s = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, flags=re.DOTALL)
    if m:
        s = m.group(1)
    else:
        i = s.find("{")
        j = s.rfind("}")
        if i != -1 and j != -1 and j > i:
            s = s[i : j + 1]
    obj = json.loads(s)
    if not isinstance(obj, dict):
        raise ValueError("Expected top-level JSON object")
    return obj


def _html_to_clean_text(raw: str, max_chars: int = 140_000) -> str:
    cleaned = re.sub(r"<(script|style|ix:header)\b[^>]*>.*?</\1>", " ", raw, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:max_chars]


def _run_claude(doc_path: Path, data_schema: dict[str, Any], model_id: str, api_key: str) -> dict[str, Any]:
    import anthropic

    client = anthropic.Anthropic(api_key=api_key)
    ext = doc_path.suffix.lower()
    content: list[dict[str, Any]] = []

    if ext == ".pdf":
        b64 = base64.standard_b64encode(doc_path.read_bytes()).decode("ascii")
        content.append({
            "type": "document",
            "source": {"type": "base64", "media_type": "application/pdf", "data": b64},
        })
    elif ext in {".jpg", ".jpeg", ".png", ".webp"}:
        mime = "image/jpeg" if ext in {".jpg", ".jpeg"} else f"image/{ext[1:]}"
        b64 = base64.standard_b64encode(doc_path.read_bytes()).decode("ascii")
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": mime, "data": b64},
        })
    else:
        raw = doc_path.read_text(encoding="utf-8", errors="replace")
        txt = _html_to_clean_text(raw) if ext in {".html", ".htm"} else raw[:140_000]
        content.append({"type": "text", "text": f"DOCUMENT CONTENT ({doc_path.name}):\n\n{txt}"})

    prompt = (
        "Extract structured data from the provided document according to the JSON Schema below.\n"
        "Rules:\n"
        "- Return ONLY a single valid JSON object matching the schema (no markdown explanation).\n"
        "- Use null for any field not present or not applicable in the document. Do not hallucinate.\n"
        "- If the document does not match the schema domain at all, return null for all fields.\n\n"
        f"JSON Schema:\n{json.dumps(data_schema, indent=2, ensure_ascii=False)}"
    )
    content.append({"type": "text", "text": prompt})

    msg = client.messages.create(
        model=model_id,
        max_tokens=8192,
        temperature=0.0,
        messages=[{"role": "user", "content": content}],
    )
    text_out = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    return _extract_json_from_text(text_out)


MODEL_SPECS: dict[str, tuple[str, dict[str, Any]]] = {
    "llama_ce": ("llama", {"tier": "cost_effective", "parse_tier": "cost_effective"}),
    "llama_agentic": ("llama", {"tier": "agentic", "parse_tier": "agentic"}),
    "llama_agentic_plus": ("llama", {"tier": "agentic", "parse_tier": "agentic_plus"}),
    "claude_haiku": ("claude", {"model_id": "claude-haiku-4-5-20251001"}),
    "claude_sonnet": ("claude", {"model_id": "claude-sonnet-4-6"}),
}


def _collect_string_mismatches(gold: Any, pred: Any, path: str = "") -> list[tuple[str, str, str]]:
    """Collect (field_path, gold_str, pred_str) pairs where both are non-equal strings."""
    out: list[tuple[str, str, str]] = []
    if isinstance(gold, dict) and isinstance(pred, dict):
        for k, gv in gold.items():
            if k in pred:
                p = f"{path}.{k}" if path else k
                out.extend(_collect_string_mismatches(gv, pred[k], p))
    elif isinstance(gold, list) and isinstance(pred, list):
        for idx in range(min(len(gold), len(pred))):
            out.extend(_collect_string_mismatches(gold[idx], pred[idx], f"{path}[{idx}]"))
    elif isinstance(gold, str) and isinstance(pred, str):
        if gold.strip() != pred.strip():
            out.append((path, gold.strip(), pred.strip()))
    return out


def _token_jaccard(a: str, b: str) -> float:
    ta = set(re.findall(r"\w+", a.lower()))
    tb = set(re.findall(r"\w+", b.lower()))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def run_benchmark(data_dir: Path, out_dir: Path, models: list[str], workers: int, score_only: bool) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    test_files = sorted(data_dir.glob("*.test.json"))
    cases_info: list[tuple[str, Path, Path, dict[str, Any]]] = []
    for tf in test_files:
        stem = tf.name.removesuffix(".test.json")
        docs = [p for p in sorted(data_dir.glob(f"{stem}.*")) if not p.name.endswith(".json") and p.is_file()]
        if not docs:
            continue
        raw_case = json.loads(tf.read_text(encoding="utf-8"))
        cases_info.append((stem, tf, docs[0], raw_case))

    llama_key = _load_key("LLAMA_CLOUD_API_KEY")
    anth_key = _load_key("ANTHROPIC_API_KEY")

    # 1) Inference pass (cached per model/doc)
    if not score_only:
        for m in models:
            kind, cfg = MODEL_SPECS[m]
            m_dir = out_dir / m
            m_dir.mkdir(parents=True, exist_ok=True)
            pending = [(stem, doc, raw) for stem, _, doc, raw in cases_info if not (m_dir / f"{stem}.pred.json").exists()]
            if not pending:
                print(f"[{m}] all {len(cases_info)} predictions cached.", flush=True)
                continue
            print(f"[{m}] running {len(pending)}/{len(cases_info)} docs (workers={workers}) ...", flush=True)

            def _one(item: tuple[str, Path, dict[str, Any]]) -> tuple[str, bool, str]:
                stem, doc, raw = item
                t0 = time.time()
                try:
                    if kind == "llama":
                        if not llama_key:
                            raise RuntimeError("LLAMA_CLOUD_API_KEY missing")
                        pred = _run_llama_extract(doc, raw["data_schema"], cfg["tier"], cfg["parse_tier"], llama_key)
                    else:
                        if not anth_key:
                            raise RuntimeError("ANTHROPIC_API_KEY missing")
                        pred = _run_claude(doc, raw["data_schema"], cfg["model_id"], anth_key)
                    payload = {"ok": True, "latency_s": round(time.time() - t0, 2), "prediction": pred}
                    (m_dir / f"{stem}.pred.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
                    return stem, True, f"{payload['latency_s']}s"
                except Exception as exc:
                    payload = {"ok": False, "latency_s": round(time.time() - t0, 2), "error": str(exc), "prediction": None}
                    (m_dir / f"{stem}.pred.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
                    return stem, False, str(exc)[:120]

            ok_n = 0
            with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
                futs = [pool.submit(_one, it) for it in pending]
                for fut in as_completed(futs):
                    stem, ok, msg = fut.result()
                    if ok:
                        ok_n += 1
                    else:
                        print(f"  [ERR] {m}/{stem}: {msg}", flush=True)
            print(f"[{m}] finished: {ok_n}/{len(pending)} succeeded.", flush=True)

    # 2) Scoring pass with ExtractBench-2 Phase 0 diagnostics
    print("\n================ EXTRACTBENCH-2 PHASE 1a (n=50) LEADERBOARD ================")
    header = f"{'Model':19s} | {'F1':6s} | {'0-Err':6s} | {'Omit':6s} | {'Ovfl':6s} | {'Extra':6s} | {'W:Fmt':6s} | {'W:Num':6s} | {'W:Part':6s} | {'W:OCR':6s} | {'W:Oth':6s} | {'RowRec':6s} | {'CntEx':6s} | {'Fail':4s}"
    print(header)
    print("-" * len(header))

    all_scores: dict[str, list[dict[str, Any]]] = {}
    string_drifts: list[dict[str, Any]] = []

    for m in models:
        m_dir = out_dir / m
        rows_m: list[dict[str, Any]] = []
        fails = 0
        for stem, tf, doc, raw in cases_info:
            pf = m_dir / f"{stem}.pred.json"
            if not pf.exists():
                continue
            pdata = json.loads(pf.read_text(encoding="utf-8"))
            pred = pdata.get("prediction")
            if not pdata.get("ok") or pred is None:
                fails += 1
                pred = {}
            tc = load_extract_test_case(tf, doc)
            res = score_extract_prediction(tc, pred, include_eb2_diagnostics=True)
            metrics = res.get("metrics") or {}
            meta = raw.get("metadata") or {}
            rows_m.append({"stem": stem, "meta": meta, "metrics": metrics, "ok": pdata.get("ok", False)})

            # Collect string mismatches for drift analysis
            for fpath, gs, ps in _collect_string_mismatches(raw.get("expected_output"), pred):
                jac = _token_jaccard(gs, ps)
                string_drifts.append({
                    "model": m,
                    "doc_id": stem,
                    "l2": meta.get("l2", ""),
                    "field": fpath,
                    "gold": gs,
                    "pred": ps,
                    "jaccard": round(jac, 3),
                })

        all_scores[m] = rows_m
        if not rows_m:
            continue

        def _avg(key: str) -> float:
            vals = [r["metrics"][key] for r in rows_m if key in r["metrics"] and r["metrics"][key] is not None]
            return sum(vals) / len(vals) if vals else 0.0

        print(
            f"{m:19s} | "
            f"{_avg('extract_unified_value_f1'):6.3f} | "
            f"{_avg('extract_unified_value_zero_error')*100:5.1f}% | "
            f"{_avg('extract_unified_value_omission_rate')*100:5.1f}% | "
            f"{_avg('extract_unified_value_overfill_rate')*100:5.1f}% | "
            f"{_avg('extract_unified_value_extra_rate')*100:5.1f}% | "
            f"{_avg('extract_unified_value_wrong_format_rate')*100:5.1f}% | "
            f"{_avg('extract_unified_value_wrong_number_rate')*100:5.1f}% | "
            f"{_avg('extract_unified_value_wrong_partial_rate')*100:5.1f}% | "
            f"{_avg('extract_unified_value_wrong_misread_rate')*100:5.1f}% | "
            f"{_avg('extract_unified_value_wrong_other_rate')*100:5.1f}% | "
            f"{_avg('extract_unified_value_array_row_recall')*100:5.1f}% | "
            f"{_avg('extract_unified_value_array_count_exact')*100:5.1f}% | "
            f"{fails:4d}"
        )

    # 3) Slice breakdown (modality, language, page_band, source_kind)
    for axis in ("modality", "language", "page_band", "source_kind"):
        print(f"\n--- F1 by {axis} ---")
        buckets = sorted({r["meta"].get(axis, "unknown") for m in models for r in all_scores.get(m, [])})
        hdr = f"{'Model':19s} | " + " | ".join(f"{b:14s}" for b in buckets)
        print(hdr)
        for m in models:
            vals_str = []
            for b in buckets:
                sub = [r["metrics"].get("extract_unified_value_f1", 0.0) for r in all_scores.get(m, []) if r["meta"].get(axis) == b]
                vals_str.append(f"{sum(sub)/len(sub):.3f} (n={len(sub):2d})   " if sub else f"{'—':14s}")
            print(f"{m:19s} | " + " | ".join(v[:14] for v in vals_str))

    # 4) Hardest docs across models
    print("\n--- Hardest 10 docs (mean F1 across all models) ---")
    by_doc: dict[str, list[float]] = defaultdict(list)
    for m in models:
        for r in all_scores.get(m, []):
            by_doc[r["stem"]].append(r["metrics"].get("extract_unified_value_f1", 0.0))
    ranked = sorted(by_doc.items(), key=lambda kv: sum(kv[1]) / max(len(kv[1]), 1))
    for stem, vals in ranked[:10]:
        per_m = " ".join(f"{v:.2f}" for v in vals)
        print(f"  {stem:46s} mean={sum(vals)/len(vals):.3f}  [{per_m}]")

    # 5) String-drift summary
    out_summary = out_dir / "summary.json"
    out_summary.write_text(json.dumps({"scores": all_scores, "string_drifts": string_drifts}, indent=2, ensure_ascii=False))
    sem_like = [d for d in string_drifts if 0.25 <= d["jaccard"] < 1.0]
    print(f"\nString mismatches total={len(string_drifts)}, partial-overlap (0.25<=J<1.0)={len(sem_like)} ({len(sem_like)/max(len(string_drifts),1):.0%})")
    print("Sample high-overlap string mismatches (potential semantic drift / formatting):")
    seen = set()
    shown = 0
    for d in sorted(sem_like, key=lambda x: -x["jaccard"]):
        key = (d["doc_id"], d["field"])
        if key in seen:
            continue
        seen.add(key)
        print(f"  [{d['model']}] {d['doc_id']}.{d['field']} (J={d['jaccard']:.2f}): gold={d['gold'][:55]!r} | pred={d['pred'][:55]!r}")
        shown += 1
        if shown >= 15:
            break
    print(f"\nFull JSON report written to {out_summary}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="llama_ce,llama_agentic,llama_agentic_plus,claude_haiku,claude_sonnet")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args()
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    run_benchmark(Path(a.dir).resolve(), Path(a.out).resolve(), models, a.workers, a.score_only)


if __name__ == "__main__":
    main()
