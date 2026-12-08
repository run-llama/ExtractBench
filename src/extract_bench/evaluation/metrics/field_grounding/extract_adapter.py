"""Shared eligibility check for field grounding annotations."""

from extract_bench.test_cases.schema import ExtractFieldTestRule


def _has_stray_tag(rule: ExtractFieldTestRule) -> bool:
    tags = {tag.casefold() for tag in rule.tags}
    return "stray" in tags or "no_value" in tags or any(tag.endswith(":stray") for tag in tags)
