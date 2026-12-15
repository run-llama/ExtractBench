"""Reconcile an agent's terminal bill with a per-attempt proxy journal."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from extract_bench.inference.cost_accounting import record_response_cost
from extract_bench.inference.providers.base import ProviderPermanentError


def reconcile(events: Sequence[Mapping[str, Any]], reported: float | None) -> dict[str, Any]:
    """Sum distinct requests once. In-flight and ambiguous calls remain unresolved."""
    requests: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for event in events:
        if event["phase"] != "ready":
            requests[event["request_id"]].append(event)
    rejected = unresolved = 0
    charges = []
    for rows in requests.values():
        phases = [row["phase"] for row in rows]
        amounts = [row["cost_usd"] for row in rows if row["phase"] == "usage"]
        if len(amounts) > 0:
            charges.append(amounts[0])
        if phases == ["start", "end"] and rows[-1]["upstream_status"] == 429:
            rejected += 1
        elif phases != ["start", "usage", "end"] or rows[-1]["reason"] is not None:
            unresolved += 1
    total = math.fsum(charges) if len(charges) > 0 else None
    # CLI token totals and per-request charges can have different float summation order.
    matched = total is not None and reported is not None and math.isclose(total, reported, rel_tol=1e-12, abs_tol=1e-12)
    return {
        "requests": len(requests),
        "http_429": rejected,
        "unresolved": unresolved,
        "observed_usd": total,
        "cli_usd": reported,
        "complete": unresolved == 0 and matched,
    }


def record_agent_cost(
    journal: Path | None,
    reported: float | None,
    usage: Mapping[str, Any],
    *,
    complete: bool,
) -> dict[str, Any]:
    if journal is None:
        return record_response_cost(reported, usage, complete=complete)
    rows = []
    if journal.is_file():
        with journal.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.endswith("\n"):
                    # Cancellation during a write leaves the last call open.
                    complete = False
                    break
                rows.append(json.loads(line))
    audit = reconcile(rows, reported)
    # Both sources describe the same attempt. Never add them together.
    audit["complete"] = complete and audit["complete"]
    amount = audit["observed_usd"] if audit["observed_usd"] is not None else reported
    ledger = record_response_cost(amount, {**usage, "proxy": audit}, complete=audit["complete"])
    return {**ledger, "proxy": audit}


def check_agent_cost(accounting: Mapping[str, Any]) -> None:
    if "proxy" in accounting and not accounting["proxy"]["complete"]:
        raise ProviderPermanentError("Unreconciled agent cost", debug_payload={"proxy": accounting["proxy"]})
