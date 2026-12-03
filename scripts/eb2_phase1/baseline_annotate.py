"""Generate baseline ExtractBench-2 annotations using LlamaCloud Extract v2.

Reads a dataset directory containing ``<stem>.<ext>`` + ``<stem>.schema.json``,
runs LlamaCloud Extract (default: ``tier=agentic``, ``parse_tier=agentic_plus``),
and writes draft ``<stem>.test.json`` files with ``human_verified: false`` ready
for human validation in ``review_app.py``.

    LLAMA_CLOUD_API_KEY=... uv run --directory ~/ExtractBench --with llama-cloud==2.5.0 \\
        python scripts/eb2_phase1/baseline_annotate.py --dir ~/ExtractBench/eb2_phase1a --workers 6
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


def _load_dotenv_key(env_file: Path | None) -> str | None:
    if os.environ.get("LLAMA_CLOUD_API_KEY"):
        return os.environ["LLAMA_CLOUD_API_KEY"]
    candidates = [p for p in [env_file, Path(".env"), Path("/Users/loganmarkewich/experimental/ocria/.env")] if p and p.exists()]
    for p in candidates:
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = line.strip()
            if s.startswith("LLAMA_CLOUD_API_KEY="):
                val = s.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    return None


def _run_llama_extract(
    file_path: Path,
    data_schema: dict[str, Any],
    *,
    api_key: str,
    tier: str = "agentic",
    parse_tier: str | None = "agentic_plus",
    system_prompt: str = "",
) -> dict[str, Any]:
    """Call LlamaCloud Extract v2 API and return extracted JSON dict."""
    from llama_cloud import LlamaCloud

    client = LlamaCloud(api_key=api_key)
    uploaded = client.files.create(file=file_path, purpose="extract")
    config: dict[str, Any] = {
        "data_schema": data_schema,
        "tier": tier,
        "cite_sources": True,
        "confidence_scores": False,
    }
    if parse_tier:
        config["parse_tier"] = parse_tier
    if system_prompt:
        config["system_prompt"] = system_prompt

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


def _empty_skeleton(data_schema: dict[str, Any]) -> dict[str, Any]:
    props = data_schema.get("properties") if isinstance(data_schema, dict) else {}
    return {k: None for k in (props or {})}


def build_draft_test_case(
    stem: str,
    data_schema: dict[str, Any],
    extracted: dict[str, Any],
    *,
    group: str = "eb2_phase1a",
    tier: str = "agentic",
    parse_tier: str | None = "agentic_plus",
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "test_id": f"{group}/{stem}",
        "group": group,
        "data_schema": data_schema,
        "expected_output": extracted,
        "_field_rules": {},
        "metadata": {
            **(metadata or {}),
            "baseline_tier": f"{tier}+{parse_tier}" if parse_tier else tier,
            "human_verified": False,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="Directory with <stem>.<ext> + <stem>.schema.json")
    ap.add_argument("--tier", default="agentic", choices=["agentic", "cost_effective"], help="Extract v2 tier")
    ap.add_argument("--parse-tier", default="agentic_plus", help="Parse tier (e.g. agentic_plus, agentic, cost_effective, or empty)")
    ap.add_argument("--group", default="eb2_phase1a")
    ap.add_argument("--workers", type=int, default=4, help="Concurrent extraction requests")
    ap.add_argument("--limit", type=int, default=0, help="Annotate at most N pending docs (0 = all)")
    ap.add_argument("--overwrite", action="store_true", help="Re-annotate even if <stem>.test.json exists")
    ap.add_argument("--skeleton", action="store_true", help="Write null-skeleton .test.json without calling API")
    ap.add_argument("--dry-run", action="store_true", help="List candidate files without calling the API")
    ap.add_argument("--env-file", default=None, help="Optional .env file containing LLAMA_CLOUD_API_KEY")
    a = ap.parse_args()

    root = Path(a.dir).resolve()
    schema_files = sorted(root.glob("*.schema.json"))
    if not schema_files:
        print(f"No *.schema.json files found in {root}")
        return

    jobs: list[tuple[str, Path, Path, Path]] = []
    for sp in schema_files:
        stem = sp.name.removesuffix(".schema.json")
        out_path = root / f"{stem}.test.json"
        if out_path.exists() and not a.overwrite:
            continue
        docs = [p for p in sorted(root.glob(f"{stem}.*")) if not p.name.endswith(".json") and p.is_file()]
        if not docs:
            print(f"[warn] no source document beside {sp.name}")
            continue
        jobs.append((stem, sp, docs[0], out_path))

    if a.limit > 0:
        jobs = jobs[: a.limit]

    if not jobs:
        print("All test cases already exist (use --overwrite to regenerate).")
        return

    if a.dry_run:
        for stem, _, doc, out_path in jobs:
            print(f"[dry-run] {doc.name} -> {out_path.name} ({a.tier}/{a.parse_tier})")
        print(f"Total: {len(jobs)} pending docs")
        return

    api_key = None if a.skeleton else _load_dotenv_key(Path(a.env_file) if a.env_file else None)
    if not a.skeleton and not api_key:
        raise SystemExit("LLAMA_CLOUD_API_KEY not found in environment or .env (or pass --skeleton)")

    def _process(item: tuple[str, Path, Path, Path]) -> tuple[str, bool, str]:
        stem, sp, doc, out_path = item
        schema_obj = json.loads(sp.read_text(encoding="utf-8"))
        sys_prompt = schema_obj.pop("_system_prompt", "") if isinstance(schema_obj, dict) else ""
        meta = schema_obj.pop("_metadata", {}) if isinstance(schema_obj, dict) else {}
        try:
            if a.skeleton:
                extracted = _empty_skeleton(schema_obj)
                tier_label = "skeleton"
                pt_label = None
            else:
                extracted = _run_llama_extract(
                    doc,
                    schema_obj,
                    api_key=api_key or "",
                    tier=a.tier,
                    parse_tier=a.parse_tier or None,
                    system_prompt=sys_prompt,
                )
                tier_label = a.tier
                pt_label = a.parse_tier or None
            draft = build_draft_test_case(
                stem, schema_obj, extracted, group=a.group, tier=tier_label, parse_tier=pt_label, metadata=meta
            )
            out_path.write_text(json.dumps(draft, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            return stem, True, f"wrote {out_path.name} ({len(extracted)} keys)"
        except Exception as exc:
            return stem, False, str(exc)

    ok_stems: set[str] = set()
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as pool:
        futs = [pool.submit(_process, j) for j in jobs]
        for fut in as_completed(futs):
            stem, ok, msg = fut.result()
            tag = "ok" if ok else "ERR"
            print(f"[{tag}] {stem}: {msg}", flush=True)
            if ok:
                ok_stems.add(stem)

    # Update manifest.jsonl status if present
    manifest_path = root / "manifest.jsonl"
    if manifest_path.exists() and ok_stems and not a.skeleton:
        rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for r in rows:
            if r.get("doc_id") in ok_stems and r.get("status") != "human_verified":
                r["status"] = "baseline_annotated"
        manifest_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    print(f"\nCompleted {len(ok_stems)}/{len(jobs)} baseline annotations.")


if __name__ == "__main__":
    main()
