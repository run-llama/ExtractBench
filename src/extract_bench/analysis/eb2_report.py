"""ExtractBench-2 Phase 0 reporting: decomposed metrics + paired bootstrap 95% CIs.

Turns per-document ``score_extract_prediction`` (or ``compute_unified_evidence_metrics``)
outputs into:
- 2 headline scalars: Calibrated Value F1 and Zero-Error Document Rate;
- 5 diagnostic axes: omission, hallucination, wrong-value, array integrity
  (row recall + exact row-count rate), and parse/failure rate;
- paired document-level bootstrap 95% CIs when comparing two runs.
"""

from __future__ import annotations

import math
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
    ("wrong_rate", "extract_unified_value_wrong_rate"),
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
    lines.append(f"| parse_failure_rate | {b_fail:.4f} | {c_fail:.4f} | {c_fail - b_fail:+.4f} | {comparison['shared_documents']} |")
    if comparison.get("underpowered"):
        lines.append(f"\n> Note: slice has {comparison['shared_documents']} docs (<100); small deltas are underpowered.")
    return "\n".join(lines)
