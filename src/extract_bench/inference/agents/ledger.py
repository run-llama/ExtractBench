"""Reconcile an agent's terminal bill with a per-attempt proxy journal."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from extract_bench.inference.agents.meter import Meter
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
from extract_bench.utils.model_prices import PricePlan

PROXY_JOURNAL = "proxy_journal"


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
    long_requests = 0
    for rows in requests.values():
        # Some providers send cumulative usage updates before EOF. Recover the last known
        # amount if the stream or worker dies before the final usage event.
        phases = [row["phase"] for row in rows if row["phase"] != "progress"]
        bill = next((row for row in reversed(rows) if row["phase"] in {"usage", "progress"}), None)
        if bill is not None:
            charges.append(bill["cost_usd"])
            long_requests += int(bill.get("long_context") is True)
        if phases == ["start", "end"] and len(rows) == 2 and rows[-1]["upstream_status"] == 429:
            rejected += 1
        elif phases != ["start", "usage", "end"] or rows[-1]["reason"] is not None:
            unresolved += 1
    total = math.fsum(charges) if len(charges) > 0 else None
    return {
        "requests": len(requests),
        "http_429": rejected,
        "unresolved": unresolved,
        "truncated": truncated,
        "long_context_requests": long_requests,
        "session_uplift": any("session_uplift_usd" in event for event in events),
        **compare_bills(total, reported, meter_complete=unresolved == 0 and not truncated, cli_complete=cli_complete),
    }


class AttemptLedger:
    """Settle once at listener shutdown, before output collection or CLI parsing."""

    def __init__(self, journal: Path) -> None:
        self.journal = journal
        self.audit: dict[str, Any] | None = None

    @contextmanager
    def measure(self) -> Generator[None]:
        emit_provider_event(
            COST_ATTEMPT_EVENT,
            **{KNOWN_COST_USD: None, COMPLETE: False, USAGE: {PROXY_JOURNAL: self.journal.name}},
        )
        try:
            yield
        finally:
            self.audit = journal_bill(self.journal, None, complete=False)
            self._publish(self.audit, {})

    def _publish(self, audit: Mapping[str, Any], usage: Mapping[str, Any]) -> None:
        emit_provider_event(
            COST_ATTEMPT_EVENT,
            **{KNOWN_COST_USD: audit["observed_usd"], COMPLETE: audit["complete"], USAGE: {**usage, "proxy": audit}},
        )

    def report(self, reported: float | None, usage: Mapping[str, Any], *, complete: bool) -> dict[str, Any]:
        """Attach diagnostics to the settled attempt. CLI data can never change the bill."""
        if self.audit is None:
            raise RuntimeError("The proxy must finish before reading its bill")
        cost = self.audit["observed_usd"]
        comparison = compare_bills(cost, reported, meter_complete=self.audit["complete"], cli_complete=complete)
        audit = {**self.audit, **comparison}
        self._publish(audit, usage)
        return {COST_USD: cost, RAW_COST_COMPLETE: audit["complete"], "proxy": audit, COST_SOURCE: "proxy"}


def journal_bill(
    journal: Path, reported: float | None, *, complete: bool, reprice: PricePlan | None = None
) -> dict[str, Any]:
    """Recover recorded amounts, or replay the counters with an explicit replacement rate plan."""
    meter = Meter(reprice) if reprice is not None else None
    truncated = False
    rows = []
    if journal.is_file():
        with journal.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.endswith("\n"):
                    # Cancellation during a write leaves the last call open.
                    truncated = True
                    break
                row = json.loads(line)
                if meter is not None and row["phase"] == "unpriced" and row["tokens"] is not None:
                    # An explicit replacement plan can estimate these counters.
                    # The terminal model mismatch keeps the attempt incomplete.
                    row["phase"] = "usage"
                if meter is not None and row["phase"] in {"progress", "usage"}:
                    row.pop("long_context", None)
                    row.pop("session_uplift_usd", None)
                    row.update(meter.charge(row["tokens"], model=row.get("model")))
                rows.append(row)
    return reconcile(rows, reported, cli_complete=complete, truncated=truncated)
