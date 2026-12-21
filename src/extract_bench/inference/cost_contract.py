"""Serialized billing keys and the cost snapshot used for repricing."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Self, cast

COST_COMPONENT_EVENT = "cost.component"
COST_ATTEMPT_EVENT = "cost.attempt"
VENDOR_USAGE_EVENT = "vendor.usage"
COMPONENT_ID = "component_id"
COST_USD = "cost_usd"
COST_IS_ESTIMATE = "cost_is_estimate"
COST_SOURCE = "cost_source"
KNOWN_COST_USD = "known_cost_usd"
COMPLETE = "complete"
USAGE = "usage"
RAW_COST_COMPLETE = "_cost_complete"
COST_ACCOUNTING = "cost_accounting"
ATTEMPT_ACCOUNTING = "_attempt_accounting"
ATTEMPTS = "attempts"
TOTAL_COST_USD = "total_cost_usd"
SUCCESSFUL_ATTEMPT_COST_USD = "successful_attempt_cost_usd"
COST_COMPLETE = "cost_complete"
COMPONENTS = "components"
OUTCOME = "outcome"
ORDINAL = "ordinal"
COST_PER_PAGE_USD = "cost_per_page_usd"
RAW_COST_USAGE_OBSERVED = "_cost_usage_observed"
VENDOR_LOGS_EVENT = "vendor.logs"
REPORTED_CALLS = "reported_calls"
UNREPORTED_CALLS = "unreported_calls"
PARSE_COST_USD = "parse_cost_usd"
EXTRACT_COST_USD = "extract_cost_usd"
PARSE_JOB_ID = "parse_job_id"
PROVIDER = "provider"
MODEL = "model"


@dataclass
class CostInfo:
    """Isolate repricing from predictions, traces and the original billing record.

    Only include recorded charges in fields so missing and null amounts stay
    distinct. config_rates updates the rates stored alongside inference settings
    in OpenAI's _config.
    """

    usage: Mapping[str, int] | None
    num_pages: int
    parse_cost_usd: float | None
    usage_observed: bool
    has_proxy: bool
    fields: dict[str, object]
    config_rates: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_output(cls, raw_output: Mapping[str, object]) -> Self:
        usage = raw_output.get(USAGE)
        pages = raw_output.get("num_pages")
        fields = {
            key: raw_output[key]
            for key in (COST_USD, COST_PER_PAGE_USD, EXTRACT_COST_USD, RAW_COST_COMPLETE)
            if key in raw_output
        }
        return cls(
            usage=usage.copy() if isinstance(usage, dict) else None,
            num_pages=cast(int, pages) if pages is not None else 0,
            parse_cost_usd=cast(float | None, raw_output.get(PARSE_COST_USD)),
            usage_observed=raw_output.get(RAW_COST_USAGE_OBSERVED) is not False,
            has_proxy="proxy" in raw_output,
            fields=fields,
        )

    def apply_to(self, raw_output: Mapping[str, object]) -> dict[str, object]:
        output = {**raw_output, **self.fields}
        config = raw_output.get("_config")
        if len(self.config_rates) > 0 and isinstance(config, dict):
            output["_config"] = {**config, **self.config_rates}
        return output
