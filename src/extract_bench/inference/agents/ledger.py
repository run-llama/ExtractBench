"""Reconcile an agent's terminal bill with a per-attempt proxy journal."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from extract_bench.inference.cost_accounting import record_response_cost
from extract_bench.inference.cost_contract import (
    COMPLETE,
    COST_ATTEMPT_EVENT,
    COST_SOURCE,
    COST_USD,
    KNOWN_COST_USD,
    RAW_COST_COMPLETE,
    USAGE,
)
from extract_bench.inference.events import emit_provider_event

PROXY_JOURNAL = "proxy_journal"


def begin_proxy_attempt(journal: Path) -> None:
    # Persist the pointer before the listener can send a paid request. The
    # settled audit replaces it when the listener exits normally.
    emit_provider_event(
        COST_ATTEMPT_EVENT,
        **{KNOWN_COST_USD: None, COMPLETE: False, USAGE: {PROXY_JOURNAL: journal.name}},
    )


def compare_bills(
    observed: float | None, reported: float | None, *, meter_complete: bool, cli_complete: bool
) -> dict[str, Any]:
    """The harness may omit or misstate its bill. Only request coverage determines completeness."""
    meter_complete = meter_complete and observed is not None
    cli_complete = cli_complete and reported is not None
    agreement = None
    if meter_complete and cli_complete and observed is not None and reported is not None:
        # Allow for the order of floating point sums across turns.
        agreement = math.isclose(observed, reported, rel_tol=1e-12, abs_tol=1e-12)
    return {
        "observed_usd": observed,
        "cli_usd": reported,
        "cli_complete": cli_complete,
        "agreement": agreement,
        "complete": meter_complete,
    }


def reconcile(
    events: Sequence[Mapping[str, Any]], reported: float | None, *, cli_complete: bool = True, truncated: bool = False
) -> dict[str, Any]:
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
    return {
        "requests": len(requests),
        "http_429": rejected,
        "unresolved": unresolved,
        "truncated": truncated,
        "session_uplift": any("session_uplift_usd" in event for event in events),
        **compare_bills(total, reported, meter_complete=unresolved == 0 and not truncated, cli_complete=cli_complete),
    }


def record_agent_cost(
    journal: Path | None,
    reported: float | None,
    usage: Mapping[str, Any],
    *,
    complete: bool,
    meter: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Use native prices only for direct runs without an independent recorder."""
    if meter is not None:
        audit = compare_bills(
            meter["cost_usd"],
            reported,
            meter_complete=meter["unresolved"] == 0,
            cli_complete=complete,
        )
        audit.update(requests=meter["requests"], unresolved=meter["unresolved"])
        ledger = record_response_cost(audit["observed_usd"], {**usage, "proxy": audit}, complete=audit["complete"])
        return {**ledger, "proxy": audit, COST_SOURCE: "proxy", "_proxy_usage": dict(meter)}
    if journal is None:
        return {**record_response_cost(reported, usage, complete=complete), COST_SOURCE: "cli"}
    return record_proxy_attempt(journal, reported, usage, complete=complete)


def record_proxy_attempt(
    journal: Path,
    reported: float | None,
    usage: Mapping[str, Any],
    *,
    complete: bool,
) -> dict[str, Any]:
    """Settle the journal at listener shutdown, then enrich the same attempt with CLI diagnostics."""
    audit = journal_bill(journal, reported, complete=complete)
    # A new component would reopen a settled attempt. Both reports describe
    # the entire journal, even if the CLI failed before producing usage.
    emit_provider_event(
        COST_ATTEMPT_EVENT,
        **{KNOWN_COST_USD: audit["observed_usd"], COMPLETE: audit["complete"], USAGE: {**usage, "proxy": audit}},
    )
    return {
        COST_USD: audit["observed_usd"],
        RAW_COST_COMPLETE: audit["complete"],
        "proxy": audit,
        COST_SOURCE: "proxy",
    }


def journal_bill(journal: Path, reported: float | None, *, complete: bool) -> dict[str, Any]:
    truncated = False
    rows = []
    if journal.is_file():
        with journal.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.endswith("\n"):
                    # Cancellation during a write leaves the last call open.
                    truncated = True
                    break
                rows.append(json.loads(line))
    return reconcile(rows, reported, cli_complete=complete, truncated=truncated)
