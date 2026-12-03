"""Apply the 3-tier string rubric to `_field_rules` across a dataset directory.

Tiers (all deterministic, zero LLM judges):
  1. Exact strings (IDs, SKUs, codes, part numbers, account numbers, enums, currencies) -> strict exact match.
  2. Date strings -> `normalizers: ["lenient_date"]`.
  3. Flexible prose / entity strings -> `normalizers: ["rouge_l"]` (with numeric + negation guards).

Preserves all existing `_field_rules` entries and `metadata.human_verified`.

Usage:
    uv run --directory ~/ExtractBench python scripts/eb2_phase1/apply_3tier_rules.py \
        --dir ~/ExtractBench/eb2_phase1a
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DATE_FIELD_NAMES = frozenset({
    "date",
    "invoice_date",
    "due_date",
    "ship_date",
    "issue_date",
    "valid_or_delivery_date",
    "pay_period_start",
    "pay_period_end",
    "pay_date",
    "bill_date",
    "effective_date",
    "expiration_date",
    "publication_date",
    "effective_or_comment_date",
    "judgment_date",
    "period_start",
    "period_end",
    "period_ended",
    "as_of_date",
    "inspection_date",
    "reinspection_due_date",
    "collection_date",
    "report_date",
    "consultation_date",
    "patient_dob",
    "statement_date",
    "date_of_birth",
    "start_date",
    "end_date",
    "first_observation_date",
    "last_observation_date",
})

EXACT_FIELD_NAMES = frozenset({
    "invoice_number",
    "document_number",
    "reference_number",
    "account_number",
    "account_number_masked",
    "employee_id",
    "member_id",
    "policy_number",
    "claim_number",
    "card_number",
    "case_number",
    "report_number",
    "report_or_accession_id",
    "lease_id",
    "packet_reference",
    "origin_certificate_number",
    "part_number",
    "sku",
    "sku_or_hs_code",
    "code",
    "cpt_code",
    "asset_id",
    "meter_number",
    "ticker",
    "omb_number",
    "form_number",
    "currency",
    "weight_unit",
    "sex",
    "email",
    "series_column",
    "cfr_citation",
    "volume_and_number",
    "tax_year",
    "unit",
    "units",
    "result_value",
    "reference_or_limit",
    "blood_pressure",
    "supply_voltage_range",
    "operating_temperature_range",
    "total_net_assets",
    "usage",
    "graduation_year",
})


def _is_string_schema(sch: Any) -> tuple[bool, bool]:
    """Return ``(is_string, is_enum)``."""
    if not isinstance(sch, dict):
        return False, False
    if sch.get("type") == "string":
        return True, bool(sch.get("enum"))
    for alt in sch.get("anyOf", []):
        if isinstance(alt, dict) and alt.get("type") == "string":
            return True, bool(alt.get("enum"))
    return False, False


def _collect_string_paths(schema: Any, prefix: str = "") -> list[tuple[str, str, bool]]:
    """Return ``(field_path, leaf_name, is_enum)`` for all string leaves (array items use `[*]`)."""
    out: list[tuple[str, str, bool]] = []
    if not isinstance(schema, dict):
        return out
    # Unwrap nullable object/array in anyOf
    eff = schema
    if "anyOf" in schema and "properties" not in schema and "items" not in schema:
        for alt in schema["anyOf"]:
            if isinstance(alt, dict) and alt.get("type") in ("object", "array"):
                eff = alt
                break

    if eff.get("type") == "object" or "properties" in eff:
        for k, sub in (eff.get("properties") or {}).items():
            path = f"{prefix}.{k}" if prefix else k
            is_str, is_enum = _is_string_schema(sub)
            if is_str:
                out.append((path, k, is_enum))
            else:
                out.extend(_collect_string_paths(sub, path))
    elif eff.get("type") == "array" and isinstance(eff.get("items"), dict):
        items = eff["items"]
        if items.get("type") == "object" or "properties" in items:
            out.extend(_collect_string_paths(items, f"{prefix}[*]"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    root = Path(a.dir).resolve()

    n_exact = n_date = n_rouge = 0
    for p in sorted(root.glob("*.test.json")):
        doc = json.loads(p.read_text(encoding="utf-8"))
        rules: dict[str, Any] = doc.get("_field_rules") or {}
        for fpath, leaf, is_enum in _collect_string_paths(doc.get("data_schema")):
            if is_enum or leaf in EXACT_FIELD_NAMES:
                n_exact += 1
                continue
            if leaf in DATE_FIELD_NAMES or leaf.endswith("_date"):
                norm = "lenient_date"
                n_date += 1
            else:
                norm = "rouge_l"
                n_rouge += 1
            entry = dict(rules.get(fpath) or {})
            norms = list(entry.get("normalizers") or [])
            if norm not in norms:
                norms.append(norm)
            entry["normalizers"] = norms
            rules[fpath] = entry
        doc["_field_rules"] = rules
        p.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Applied 3-tier string rules across 50 cases: exact={n_exact}, lenient_date={n_date}, rouge_l={n_rouge}")


if __name__ == "__main__":
    main()
