"""Serialized billing keys and the cost snapshot used for repricing."""

from collections.abc import Mapping, Sequence
from typing import Final, NotRequired, TypedDict, cast

COST_COMPONENT_EVENT: Final = "cost.component"
COST_ATTEMPT_EVENT: Final = "cost.attempt"
VENDOR_USAGE_EVENT: Final = "vendor.usage"
COMPONENT_ID: Final = "component_id"
COST_USD: Final = "cost_usd"
COST_IS_ESTIMATE: Final = "cost_is_estimate"
COST_SOURCE: Final = "cost_source"
KNOWN_COST_USD: Final = "known_cost_usd"
COMPLETE: Final = "complete"
USAGE: Final = "usage"
RAW_COST_COMPLETE: Final = "_cost_complete"
COST_ACCOUNTING: Final = "cost_accounting"
ATTEMPT_ACCOUNTING: Final = "_attempt_accounting"
ATTEMPTS: Final = "attempts"
TOTAL_COST_USD: Final = "total_cost_usd"
SUCCESSFUL_ATTEMPT_COST_USD: Final = "successful_attempt_cost_usd"
COST_COMPLETE: Final = "cost_complete"
COMPONENTS: Final = "components"
OUTCOME: Final = "outcome"
ORDINAL: Final = "ordinal"
COST_PER_PAGE_USD: Final = "cost_per_page_usd"
RAW_COST_USAGE_OBSERVED: Final = "_cost_usage_observed"
VENDOR_LOGS_EVENT: Final = "vendor.logs"
REPORTED_CALLS: Final = "reported_calls"
UNREPORTED_CALLS: Final = "unreported_calls"
PARSE_COST_USD: Final = "parse_cost_usd"
CODEGEN_COST_USD: Final = "codegen_cost_usd"
CODEGEN_CALLS: Final = "codegen_calls"
EXTRACT_COST_USD: Final = "extract_cost_usd"
PARSE_JOB_ID: Final = "parse_job_id"
PROVIDER: Final = "provider"
MODEL: Final = "model"


class CostInfo(TypedDict):
    """Pricing inputs and recorded charges. An absent cost differs from an explicit null."""

    usage: Mapping[str, int] | None
    num_pages: int
    parse_cost_usd: float | None
    usage_observed: bool
    has_proxy: bool
    cost_usd: NotRequired[float | None]
    cost_per_page_usd: NotRequired[float | None]
    extract_cost_usd: NotRequired[float | None]
    codegen_cost_usd: NotRequired[float | None]
    codegen_calls: NotRequired[Sequence[Mapping[str, int]]]
    _cost_complete: NotRequired[bool]
    pricing: NotRequired[Mapping[str, float]]
    input_price_per_1m: NotRequired[float]
    output_price_per_1m: NotRequired[float]
    cached_input_price_per_1m: NotRequired[float]


_CHARGES: Final = (COST_USD, COST_PER_PAGE_USD, EXTRACT_COST_USD, CODEGEN_COST_USD, RAW_COST_COMPLETE)
_CONFIG_RATES: Final = ("input_price_per_1m", "output_price_per_1m", "cached_input_price_per_1m")


def cost_info(raw_output: Mapping[str, object]) -> CostInfo:
    """Give the provider a fresh snapshot without prediction or trace data."""
    usage = raw_output.get(USAGE)
    pages = raw_output.get("num_pages")
    return cast(
        CostInfo,
        {
            **{key: raw_output[key] for key in _CHARGES if key in raw_output},
            **({CODEGEN_CALLS: raw_output[CODEGEN_CALLS]} if CODEGEN_CALLS in raw_output else {}),
            USAGE: usage.copy() if isinstance(usage, dict) else None,
            "num_pages": pages if pages is not None else 0,
            PARSE_COST_USD: raw_output.get(PARSE_COST_USD),
            "usage_observed": raw_output.get(RAW_COST_USAGE_OBSERVED) is not False,
            "has_proxy": "proxy" in raw_output,
        },
    )


def with_costs(raw_output: Mapping[str, object], costs: CostInfo) -> dict[str, object]:
    """Write back only charges and rates. Direct providers store their rates inside _config."""
    output = dict(raw_output)
    output.update((key, value) for key, value in costs.items() if key in _CHARGES or key == "pricing")
    config = raw_output.get("_config")
    rates = {key: value for key, value in costs.items() if key in _CONFIG_RATES}
    if len(rates) > 0 and isinstance(config, dict):
        output["_config"] = {**config, **rates}
    return output
