"""ExtractBench-2 Phase 1 manifest generator & quota validator.

Targets are grounded in the 33,038-capture production analysis (sqrt-weighted,
documents only, excluding the 2-project non-document lifestyle photo outlier).

    uv run --project ~/ExtractBench python scripts/eb2_phase1/manifest_spec.py init ./eb2_phase1a --pilot
    uv run --project ~/ExtractBench python scripts/eb2_phase1/manifest_spec.py validate ./eb2_phase1a/manifest.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

# Full Phase 1 (450 docs) and Phase 1a pilot (50 docs) L1/L2 quotas
L1_QUOTAS_450: list[tuple[str, str, int]] = [
    ("transactional", "invoice", 50),
    ("transactional", "shipping_logistics", 25),
    ("transactional", "po_quote", 15),
    ("transactional", "receipt", 10),
    ("transactional", "payroll_payslip", 10),
    ("transactional", "utility_bill", 5),
    ("education", "exam_coursework", 25),
    ("education", "academic_record", 20),
    ("legal", "contract", 15),
    ("legal", "regulatory_policy", 15),
    ("legal", "court_litigation", 10),
    ("statements", "bank_credit_card", 25),
    ("statements", "investment_fund", 10),
    ("statements", "remittance_commission", 5),
    ("technical", "datasheet_spec", 20),
    ("technical", "inspection_maintenance", 10),
    ("healthcare", "lab_diagnostic", 10),
    ("healthcare", "clinical_note", 10),
    ("healthcare", "drug_clinical_info", 5),
    ("catalogs", "price_list_brochure", 25),
    ("financial_reports", "financial_statement", 25),
    ("hr", "resume_cv", 12),
    ("hr", "employment_doc", 8),
    ("insurance", "claim_eob", 10),
    ("insurance", "policy_quote", 10),
    ("identity", "personal_id_reg", 10),
    ("forms", "generic_form", 10),
    ("tax", "tax_form", 10),
    ("real_estate", "deed_lease_listing", 10),
    ("tabular", "spreadsheet_log", 8),
    ("mixed_packets", "multi_doc_bundle", 7),
    ("abstention", "schema_doc_mismatch", 10),
]

L1_QUOTAS_50: list[tuple[str, str, int]] = [
    ("transactional", "invoice", 5),
    ("transactional", "shipping_logistics", 3),
    ("transactional", "po_quote", 2),
    ("transactional", "receipt", 1),
    ("transactional", "payroll_payslip", 1),
    ("transactional", "utility_bill", 1),
    ("education", "exam_coursework", 3),
    ("education", "academic_record", 2),
    ("legal", "contract", 2),
    ("legal", "regulatory_policy", 1),
    ("legal", "court_litigation", 1),
    ("statements", "bank_credit_card", 3),
    ("statements", "investment_fund", 1),
    ("technical", "datasheet_spec", 2),
    ("technical", "inspection_maintenance", 1),
    ("healthcare", "lab_diagnostic", 2),
    ("healthcare", "clinical_note", 1),
    ("catalogs", "price_list_brochure", 3),
    ("financial_reports", "financial_statement", 3),
    ("hr", "resume_cv", 2),
    ("insurance", "claim_eob", 1),
    ("insurance", "policy_quote", 1),
    ("identity", "personal_id_reg", 1),
    ("forms", "generic_form", 1),
    ("tax", "tax_form", 1),
    ("real_estate", "deed_lease_listing", 1),
    ("tabular", "spreadsheet_log", 1),
    ("mixed_packets", "multi_doc_bundle", 1),
    ("abstention", "schema_doc_mismatch", 2),
]

TARGET_SHARES = {
    "modality": {"digital_pdf": 0.53, "scanned_pdf": 0.20, "photo_image": 0.17, "text_html": 0.10},
    "page_band": {"1p": 0.55, "2-5p": 0.21, "6-20p": 0.17, "21+p": 0.07},
    "language": {"en": 0.74, "latin_non_en": 0.19, "non_latin": 0.07},
}

# Natural domain preferences so we never assign e.g. a 21+p driver's license or a 1p multi-doc packet.
_L2_LONG_AFFINITY: dict[str, int] = {
    "multi_doc_bundle": 100,
    "financial_statement": 95,
    "contract": 90,
    "regulatory_policy": 88,
    "court_litigation": 85,
    "datasheet_spec": 82,
    "price_list_brochure": 80,
    "spreadsheet_log": 75,
    "policy_quote": 70,
    "exam_coursework": 65,
    "investment_fund": 60,
    "deed_lease_listing": 58,
    "inspection_maintenance": 55,
    "drug_clinical_info": 52,
    "shipping_logistics": 48,
    "bank_credit_card": 45,
    "claim_eob": 42,
    "invoice": 40,
    "clinical_note": 38,
    "lab_diagnostic": 35,
    "po_quote": 32,
    "academic_record": 30,
    "resume_cv": 28,
    "employment_doc": 26,
    "schema_doc_mismatch": 25,
    "tax_form": 22,
    "remittance_commission": 20,
    "generic_form": 15,
    "utility_bill": 12,
    "payroll_payslip": 10,
    "receipt": 5,
    "personal_id_reg": 1,
}

_PHOTO_AFFINITY: dict[str, int] = {
    "personal_id_reg": 100,
    "receipt": 98,
    "utility_bill": 90,
    "payroll_payslip": 85,
    "generic_form": 80,
    "shipping_logistics": 75,
    "invoice": 72,
    "lab_diagnostic": 70,
    "academic_record": 68,
    "price_list_brochure": 65,
    "inspection_maintenance": 62,
    "exam_coursework": 60,
    "tax_form": 55,
}

_TEXT_HTML_AFFINITY: dict[str, int] = {
    "spreadsheet_log": 100,
    "regulatory_policy": 95,
    "financial_statement": 90,
    "drug_clinical_info": 88,
    "policy_quote": 85,
    "price_list_brochure": 80,
    "datasheet_spec": 75,
    "court_litigation": 72,
    "contract": 70,
    "exam_coursework": 65,
    "resume_cv": 60,
    "schema_doc_mismatch": 55,
}


def _exact_counts(shares: dict[str, float], total: int) -> dict[str, int]:
    raw = {k: v * total for k, v in shares.items()}
    counts = {k: int(v) for k, v in raw.items()}
    rem = total - sum(counts.values())
    for k, _ in sorted(raw.items(), key=lambda kv: kv[1] - int(kv[1]), reverse=True)[:rem]:
        counts[k] += 1
    return counts


def _exact_axis_buckets(shares: dict[str, float], total: int, stride: int) -> list[str]:
    counts = _exact_counts(shares, total)
    pool: list[str] = []
    for k, c in counts.items():
        pool.extend([k] * c)
    n = len(pool)
    step = stride
    while step > 1 and (n % step == 0 or any(n % d == 0 and step % d == 0 for d in range(2, min(n, step) + 1))):
        step += 1
    return [pool[(i * step) % n] for i in range(n)]


PII_SYNTHETIC_L2S = frozenset({"payroll_payslip", "bank_credit_card", "clinical_note", "claim_eob", "personal_id_reg", "resume_cv"})


def build_manifest(pilot: bool = False) -> list[dict[str, Any]]:
    quotas = L1_QUOTAS_50 if pilot else L1_QUOTAS_450
    total = sum(c for _, _, c in quotas)
    pb_counts = _exact_counts(TARGET_SHARES["page_band"], total)
    mod_counts = _exact_counts(TARGET_SHARES["modality"], total)
    languages = _exact_axis_buckets(TARGET_SHARES["language"], total, stride=19)

    slots: list[dict[str, Any]] = []
    idx = 0
    for l1, l2, count in quotas:
        for j in range(count):
            slots.append(
                {
                    "doc_id": f"eb2_{l1}_{l2}_{j + 1:03d}",
                    "l1": l1,
                    "l2": l2,
                    "modality": "digital_pdf",
                    "page_band": "1p",
                    "language": languages[idx],
                    "source_kind": "synthetic_clean" if l2 in PII_SYNTHETIC_L2S else "public_open",
                    "source_url": "",
                    "license": "",
                    "file_path": "",
                    "schema_path": "",
                    "status": "todo",  # todo -> sourced -> baseline_annotated -> human_verified
                }
            )
            idx += 1

    # 1) Assign page bands by natural long-doc affinity (21+p -> 6-20p -> 2-5p -> 1p)
    order_by_len = sorted(range(total), key=lambda i: (_L2_LONG_AFFINITY.get(slots[i]["l2"], 30), i), reverse=True)
    cursor = 0
    for band in ("21+p", "6-20p", "2-5p", "1p"):
        for _ in range(pb_counts[band]):
            slots[order_by_len[cursor]]["page_band"] = band
            cursor += 1

    # 2) Assign modalities respecting page_band (photo_image ONLY on 1p docs!)
    assigned_mod: set[int] = set()
    one_p = [i for i in range(total) if slots[i]["page_band"] == "1p"]
    one_p.sort(key=lambda i: (_PHOTO_AFFINITY.get(slots[i]["l2"], 20), i), reverse=True)
    for i in one_p[: mod_counts["photo_image"]]:
        slots[i]["modality"] = "photo_image"
        assigned_mod.add(i)

    rem_html = [i for i in range(total) if i not in assigned_mod]
    rem_html.sort(key=lambda i: (_TEXT_HTML_AFFINITY.get(slots[i]["l2"], 10), i), reverse=True)
    for i in rem_html[: mod_counts["text_html"]]:
        slots[i]["modality"] = "text_html"
        assigned_mod.add(i)

    rem_scan = [i for i in range(total) if i not in assigned_mod]
    stride = max(1, len(rem_scan) // max(1, mod_counts["scanned_pdf"]))
    seen_s: set[int] = set()
    unique_scans = []
    for k in range(len(rem_scan)):
        cand = rem_scan[(k * stride) % len(rem_scan)]
        if cand not in seen_s:
            seen_s.add(cand)
            unique_scans.append(cand)
    for i in unique_scans[: mod_counts["scanned_pdf"]]:
        slots[i]["modality"] = "scanned_pdf"
        assigned_mod.add(i)

    return slots


def validate_manifest(path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    n = len(rows)
    report: dict[str, Any] = {
        "total_docs": n,
        "by_status": dict(Counter(r.get("status", "unknown") for r in rows)),
        "by_l1": dict(Counter(r["l1"] for r in rows).most_common()),
        "by_source_kind": dict(Counter(r.get("source_kind", "unknown") for r in rows)),
        "axes": {},
    }
    for axis, targets in TARGET_SHARES.items():
        counts = Counter(r.get(axis, "unknown") for r in rows)
        report["axes"][axis] = {
            k: {"count": counts[k], "share": round(counts[k] / n, 3) if n else 0.0, "target": t}
            for k, t in targets.items()
        }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_init = sub.add_parser("init", help="Create a starter manifest.jsonl with target quotas")
    p_init.add_argument("out_dir")
    p_init.add_argument("--pilot", action="store_true", help="Build 50-doc Phase 1a pilot instead of full 450-doc set")
    p_val = sub.add_parser("validate", help="Check manifest coverage against target distributions")
    p_val.add_argument("manifest")
    a = ap.parse_args()

    if a.cmd == "init":
        out = Path(a.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        rows = build_manifest(pilot=a.pilot)
        mpath = out / "manifest.jsonl"
        mpath.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        print(f"Wrote {len(rows)} target slots to {mpath}")
        print(json.dumps(validate_manifest(mpath), indent=2))
    else:
        print(json.dumps(validate_manifest(Path(a.manifest)), indent=2))


if __name__ == "__main__":
    main()
