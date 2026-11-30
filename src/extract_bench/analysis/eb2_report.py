"""ExtractBench-2 Phase 0 reporting: decomposed metrics, error sub-kinds, slicing, and paired bootstrap 95% CIs.

Turns per-document ``score_extract_prediction(..., include_eb2_diagnostics=True)``
outputs into:
- 2 headline scalars: Calibrated Value F1 and Zero-Error Document Rate;
- decomposed diagnostic axes: omission, hallucination (split into overfill vs. extra),
  wrong value (split into format / number / partial / misread / other), array integrity
  (row recall + exact row-count rate), and parse/failure rate;
- automatic slicing by language and document complexity (page band, schema size, structure);
- paired document-level bootstrap 95% CIs when comparing two runs.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

HEADLINE_METRICS = (
    ("value_f1", "extract_unified_value_f1"),
    ("zero_error_rate", "extract_unified_value_zero_error"),
)

DIAGNOSTIC_METRICS = (
    ("omission_rate", "extract_unified_value_omission_rate"),
    ("hallucination_rate", "extract_unified_value_hallucination_rate"),
    ("overfill_rate", "extract_unified_value_overfill_rate"),
    ("extra_rate", "extract_unified_value_extra_rate"),
    ("wrong_rate", "extract_unified_value_wrong_rate"),
    ("wrong_format_rate", "extract_unified_value_wrong_format_rate"),
    ("wrong_number_rate", "extract_unified_value_wrong_number_rate"),
    ("wrong_partial_rate", "extract_unified_value_wrong_partial_rate"),
    ("wrong_misread_rate", "extract_unified_value_wrong_misread_rate"),
    ("wrong_other_rate", "extract_unified_value_wrong_other_rate"),
    ("array_row_recall", "extract_unified_value_array_row_recall"),
    ("array_count_exact", "extract_unified_value_array_count_exact"),
)


@dataclass(frozen=True)
class BootstrapDelta:
    """Paired bootstrap summary for ``candidate - baseline`` over shared documents."""

    n_docs: int
    baseline_mean: float
    candidate_mean: float
    diff: float
    ci_low: float
    ci_high: float
    per_doc_sd: float
    significant: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_docs": self.n_docs,
            "baseline_mean": round(self.baseline_mean, 4),
            "candidate_mean": round(self.candidate_mean, 4),
            "diff": round(self.diff, 4),
            "ci_low": round(self.ci_low, 4),
            "ci_high": round(self.ci_high, 4),
            "per_doc_sd": round(self.per_doc_sd, 4),
            "significant": self.significant,
        }


def _walk_strings_and_shape(obj: Any, depth: int = 0) -> tuple[list[str], int, int]:
    """Return (string_values, leaf_count, max_array_nesting_depth)."""
    if isinstance(obj, Mapping):
        strs: list[str] = []
        leaves = 0
        arr_depth = 0
        for v in obj.values():
            s, lf, ad = _walk_strings_and_shape(v, depth + 1)
            strs.extend(s)
            leaves += lf
            arr_depth = max(arr_depth, ad)
        return strs, leaves, arr_depth
    if isinstance(obj, list):
        is_obj_list = any(isinstance(x, Mapping) for x in obj)
        strs = []
        leaves = 0
        arr_depth = 1 if is_obj_list else 0
        for item in obj:
            s, lf, ad = _walk_strings_and_shape(item, depth + 1)
            strs.extend(s)
            leaves += lf
            arr_depth = max(arr_depth, ad + (1 if is_obj_list else 0))
        return strs, max(leaves, 1 if not is_obj_list else 0), arr_depth
    if isinstance(obj, str):
        return [obj], 1, 0
    return [], 1, 0


def infer_language_script(texts: Sequence[str]) -> str:
    """Lightweight, zero-dependency script/language bucket from extracted text."""
    cjk = cyrillic = arabic = accented = latin = 0
    for text in texts:
        for ch in text:
            code = ord(ch)
            if 0x4E00 <= code <= 0x9FFF or 0x3040 <= code <= 0x30FF or 0xAC00 <= code <= 0xD7AF:
                cjk += 1
            elif 0x0400 <= code <= 0x04FF:
                cyrillic += 1
            elif 0x0600 <= code <= 0x06FF:
                arabic += 1
            elif ch.isalpha():
                if code < 128:
                    latin += 1
                else:
                    accented += 1
    total = cjk + cyrillic + arabic + accented + latin
    if total == 0:
        return "numeric_or_empty"
    if cjk / total >= 0.05:
        return "cjk"
    if cyrillic / total >= 0.05:
        return "cyrillic"
    if arabic / total >= 0.05:
        return "arabic"
    if accented / total >= 0.02:
        return "latin_non_en"
    return "en"


def infer_doc_tags(
    expected_output: Any,
    *,
    pages: int | None = None,
    expected_cells: int | None = None,
) -> dict[str, str]:
    """Derive deterministic language and complexity slice tags for a document."""
    strs, leaf_count, arr_depth = _walk_strings_and_shape(expected_output)
    n_cells = expected_cells if expected_cells is not None else leaf_count
    if n_cells <= 20:
        schema_size = "<=20"
    elif n_cells <= 100:
        schema_size = "21-100"
    else:
        schema_size = ">100"

    if arr_depth == 0:
        structure = "flat"
    elif arr_depth == 1:
        structure = "arrays"
    else:
        structure = "nested_arrays"

    tags = {
        "language": infer_language_script(strs),
        "schema_size": schema_size,
        "structure": structure,
    }
    if pages is not None:
        if pages <= 1:
            tags["page_band"] = "1p"
        elif pages <= 5:
            tags["page_band"] = "2-5p"
        elif pages <= 20:
            tags["page_band"] = "6-20p"
        else:
            tags["page_band"] = "20p+"
    return tags


def paired_bootstrap_ci(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> BootstrapDelta:
    """Paired document-level bootstrap 95% CI for ``mean(candidate - baseline)``."""
    if len(baseline) != len(candidate):
        raise ValueError(f"Mismatched lengths: {len(baseline)} vs {len(candidate)}")
    n = len(baseline)
    if n == 0:
        return BootstrapDelta(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)

    a = np.asarray(baseline, dtype=np.float64)
    b = np.asarray(candidate, dtype=np.float64)
    diffs = b - a
    mean_diff = float(diffs.mean())
    sd = float(diffs.std(ddof=1)) if n > 1 else 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    sig = bool(lo > 0.0 or hi < 0.0)
    return BootstrapDelta(
        n_docs=n,
        baseline_mean=float(a.mean()),
        candidate_mean=float(b.mean()),
        diff=mean_diff,
        ci_low=lo,
        ci_high=hi,
        per_doc_sd=sd,
        significant=sig,
    )


def summarize_eb2_docs(docs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate Phase 0 metrics across per-document records.

    Each record is expected to contain ``metrics`` (dict of metric_name -> float)
    and optionally ``parsed`` (bool, defaults to True when metrics are non-empty).
    Failed/unparsed documents score 0.0 on ``value_f1`` and ``zero_error_rate``
    and are counted in ``parse_failure_rate``.
    """
    n = len(docs)
    if n == 0:
        return {"documents": 0}

    n_failed = 0
    buckets: dict[str, list[float]] = {k: [] for k, _ in (*HEADLINE_METRICS, *DIAGNOSTIC_METRICS)}
    for doc in docs:
        metrics = doc.get("metrics") or {}
        parsed = bool(doc.get("parsed", bool(metrics)))
        if not parsed:
            n_failed += 1
            buckets["value_f1"].append(0.0)
            buckets["zero_error_rate"].append(0.0)
            continue
        for short_name, metric_key in HEADLINE_METRICS:
            buckets[short_name].append(float(metrics.get(metric_key, 0.0)))
        for short_name, metric_key in DIAGNOSTIC_METRICS:
            if metric_key in metrics:
                buckets[short_name].append(float(metrics[metric_key]))

    summary: dict[str, Any] = {
        "documents": n,
        "parse_failure_rate": round(n_failed / n, 4),
        "underpowered": n < 100,
    }
    for short_name, vals in buckets.items():
        summary[short_name] = round(float(np.mean(vals)), 4) if vals else None
        if short_name in ("array_row_recall", "array_count_exact"):
            summary[f"{short_name}_n"] = len(vals)
    return summary


def summarize_by_slice(
    docs: Sequence[Mapping[str, Any]],
    slice_key: str,
) -> dict[str, dict[str, Any]]:
    """Group per-document records by ``doc['tags'][slice_key]`` and summarize each slice."""
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for doc in docs:
        val = (doc.get("tags") or {}).get(slice_key, "unknown")
        grouped[str(val)].append(doc)
    return {k: summarize_eb2_docs(v) for k, v in sorted(grouped.items())}


def compare_eb2_runs(
    baseline_by_id: Mapping[str, Mapping[str, Any]],
    candidate_by_id: Mapping[str, Mapping[str, Any]],
    *,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired comparison of two runs over their shared document IDs."""
    shared = sorted(set(baseline_by_id) & set(candidate_by_id))
    deltas: dict[str, dict[str, Any]] = {}
    for short_name, metric_key in (*HEADLINE_METRICS, *DIAGNOSTIC_METRICS):
        a_vals: list[float] = []
        b_vals: list[float] = []
        for did in shared:
            am = baseline_by_id[did].get("metrics") or {}
            bm = candidate_by_id[did].get("metrics") or {}
            if short_name in ("value_f1", "zero_error_rate"):
                a_vals.append(float(am.get(metric_key, 0.0)) if baseline_by_id[did].get("parsed", bool(am)) else 0.0)
                b_vals.append(float(bm.get(metric_key, 0.0)) if candidate_by_id[did].get("parsed", bool(bm)) else 0.0)
            elif metric_key in am and metric_key in bm:
                a_vals.append(float(am[metric_key]))
                b_vals.append(float(bm[metric_key]))
        if a_vals:
            deltas[short_name] = paired_bootstrap_ci(a_vals, b_vals, n_resamples=n_resamples, seed=seed).to_dict()
    return {
        "shared_documents": len(shared),
        "underpowered": len(shared) < 100,
        "baseline": summarize_eb2_docs([baseline_by_id[d] for d in shared]),
        "candidate": summarize_eb2_docs([candidate_by_id[d] for d in shared]),
        "deltas": deltas,
    }


def compare_by_slice(
    baseline_by_id: Mapping[str, Mapping[str, Any]],
    candidate_by_id: Mapping[str, Mapping[str, Any]],
    slice_key: str,
    *,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> dict[str, dict[str, Any]]:
    """Run ``compare_eb2_runs`` separately for each value of ``tags[slice_key]``."""
    shared = sorted(set(baseline_by_id) & set(candidate_by_id))
    grouped: dict[str, list[str]] = defaultdict(list)
    for did in shared:
        val = (baseline_by_id[did].get("tags") or candidate_by_id[did].get("tags") or {}).get(slice_key, "unknown")
        grouped[str(val)].append(did)
    return {
        k: compare_eb2_runs(
            {d: baseline_by_id[d] for d in dids},
            {d: candidate_by_id[d] for d in dids},
            n_resamples=n_resamples,
            seed=seed,
        )
        for k, dids in sorted(grouped.items())
    }


def format_eb2_comparison_md(
    comparison: Mapping[str, Any],
    *,
    baseline_name: str = "baseline",
    candidate_name: str = "candidate",
) -> str:
    """Format a ``compare_eb2_runs`` dict as a compact markdown table."""
    lines = [
        f"| Metric | {baseline_name} | {candidate_name} | Delta (95% CI) | n |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, d in comparison["deltas"].items():
        sig = " *" if d["significant"] else ""
        lines.append(
            f"| {name} | {d['baseline_mean']:.4f} | {d['candidate_mean']:.4f} | "
            f"{d['diff']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]{sig} | {d['n_docs']} |"
        )
    b_fail = comparison["baseline"].get("parse_failure_rate", 0.0)
    c_fail = comparison["candidate"].get("parse_failure_rate", 0.0)
    lines.append(
        f"| parse_failure_rate | {b_fail:.4f} | {c_fail:.4f} | {c_fail - b_fail:+.4f} | {comparison['shared_documents']} |"
    )
    if comparison.get("underpowered"):
        lines.append(f"\n> Note: slice has {comparison['shared_documents']} docs (<100); small deltas are underpowered.")
    return "\n".join(lines)
