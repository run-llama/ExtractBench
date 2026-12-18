"""Fail-closed lint for extract ground-truth sidecars (``<stem>.test.json``).

Every extract GT family (synthetic long lists, the schema pipeline, extract-first
forms) writes its own sidecar, and each one has shipped a shape the bench only
papered over later. The public corpus audit (ExtractBench issue #5) found four
docs whose ``expected_output`` carried keys their own ``data_schema`` never
declared, one ``number`` leaf shipped as the string ``"2029"``, and 45 docs on
the legacy ``test_rules`` list instead of the ``_field_rules`` dict. Each of
those is decidable from the payload alone, so this module decides it once, at
write time, instead of after the corpus has shipped.

A payload passes when:

1. ``expected_output`` conforms to ``data_schema`` — no undeclared key, no
   scalar of a type the schema does not allow. These are the same two gates the
   code-gen extractor applies to provider output (``table_codegen/schema_utils``);
   they were simply never pointed at the ground truth.
2. Field rules live in exactly one container, the ``_field_rules`` dict keyed by
   field path. Every entry validates as an ``ExtractFieldTestRule`` and its path
   resolves in both the schema and the ground truth (a null ancestor in the
   ground truth counts as resolved: the leaf is vacuously absent).
3. When a field has a non-singleton range, at least one exact reading or
   range must cover its reference. Otherwise Value F1 would also accept an
   implicit answer outside the annotated set.

The lint is pure — parsed payload in, findings out — so the same function gates
a writer (refuse the file), a tree (``extract-bench dataset lint``) and an export.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from extract_bench.evaluation.metrics.field_grounding.evidence_comparator import parse_match_by_keys
from extract_bench.inference.providers.extract.table_codegen.schema_utils import (
    effective_schema,
    invalid_output_values,
    resolve_refs,
    unknown_output_fields,
)
from extract_bench.test_cases.extract_field_paths import get_path, parse_field_path
from extract_bench.test_cases.schema import ExtractFieldTestRule, FieldEvidence, is_finite_number

__all__ = [
    "FIELD_RULES_KEY",
    "LEGACY_RULES_KEY",
    "LintFinding",
    "lint_extract_sidecar",
]

FIELD_RULES_KEY = "_field_rules"
LEGACY_RULES_KEY = "test_rules"
_ABSENT = object()


@dataclass(frozen=True)
class LintFinding:
    """One defect: a stable dotted ``code``, where it is, and why it fails."""

    code: str
    path: str
    message: str

    def render(self) -> str:
        return f"{self.code} {self.path}: {self.message}"


def lint_extract_sidecar(payload: dict[str, Any], *, allow_legacy_rules: bool = False) -> list[LintFinding]:
    """Return every finding for one parsed sidecar; an empty list means it ships.

    ``allow_legacy_rules`` tolerates the ``test_rules`` list container — for
    migration tooling that reads legacy files, never for a writer.
    """
    schema = payload.get("data_schema")
    if not isinstance(schema, dict):
        return [LintFinding("schema.missing", "data_schema", "must be a JSON Schema object")]
    resolved: dict[str, Any] = resolve_refs(schema)

    findings: list[LintFinding] = []

    output = payload.get("expected_output")
    if not isinstance(output, dict):
        findings.append(LintFinding("output.missing", "expected_output", "must be an object"))
        output = None
    else:
        findings.extend(
            LintFinding("output.unknown_field", f"expected_output{path}", "key is not declared by data_schema")
            for path in unknown_output_fields(output, resolved)
        )
        for message in invalid_output_values(output, resolved):
            where, _, detail = message.partition(": ")
            findings.append(LintFinding("output.type_mismatch", f"expected_output{where.rstrip('/')}", detail))

    rules, container_findings = _rules_container(payload, allow_legacy_rules)
    findings.extend(container_findings)
    findings.extend(_lint_rules(rules, resolved, output))
    return findings


# ---------------------------------------------------------------------------
# rules


def _rules_container(
    payload: dict[str, Any], allow_legacy_rules: bool
) -> tuple[list[tuple[str, Any]], list[LintFinding]]:
    """Every (field_path, rule body) pair, whichever container holds them, plus
    findings about the container itself."""
    field_rules = payload.get(FIELD_RULES_KEY)
    legacy_rules = payload.get(LEGACY_RULES_KEY)
    findings: list[LintFinding] = []
    if field_rules is not None and legacy_rules is not None:
        findings.append(
            LintFinding(
                "rules.both_containers",
                LEGACY_RULES_KEY,
                f"sidecar carries both {FIELD_RULES_KEY} and {LEGACY_RULES_KEY}; keep the dict, drop the list",
            )
        )
    if field_rules is not None:
        if not isinstance(field_rules, dict):
            findings.append(
                LintFinding(
                    "rules.not_object",
                    FIELD_RULES_KEY,
                    f"must be an object keyed by field_path, got {type(field_rules).__name__}",
                )
            )
            return [], findings
        return list(field_rules.items()), findings
    if legacy_rules is None:
        return [], findings
    if not allow_legacy_rules:
        findings.append(
            LintFinding(
                "rules.legacy_container",
                LEGACY_RULES_KEY,
                f"legacy list container; rules ship as the {FIELD_RULES_KEY} dict keyed by field_path",
            )
        )
    if not isinstance(legacy_rules, list):
        findings.append(
            LintFinding("rules.not_list", LEGACY_RULES_KEY, f"must be a list, got {type(legacy_rules).__name__}")
        )
        return [], findings
    rules: list[tuple[str, Any]] = []
    for index, rule in enumerate(legacy_rules):
        where = f"{LEGACY_RULES_KEY}[{index}]"
        if not isinstance(rule, dict):
            findings.append(LintFinding("rules.entry_not_object", where, f"got {type(rule).__name__}"))
            continue
        field_path = rule.get("field_path")
        if not isinstance(field_path, str) or not field_path:
            findings.append(LintFinding("rules.entry_missing_path", where, "rule has no field_path"))
            continue
        rules.append((field_path, {k: v for k, v in rule.items() if k != "field_path"}))
    return rules, findings


def _lint_rules(
    rules: list[tuple[str, Any]], resolved_schema: dict[str, Any], output: dict[str, Any] | None
) -> list[LintFinding]:
    findings: list[LintFinding] = []
    root = effective_schema(resolved_schema)
    for field_path, body in rules:
        where = f"{FIELD_RULES_KEY}[{field_path!r}]"
        if not isinstance(body, dict):
            findings.append(LintFinding("rules.entry_not_object", where, f"got {type(body).__name__}"))
            continue
        rule_type = body.get("type")
        if rule_type not in (None, "extract_field"):
            findings.append(
                LintFinding(
                    "rules.entry_type", where, f"{FIELD_RULES_KEY} holds extract_field rules only, got {rule_type!r}"
                )
            )
            continue
        try:
            rule = ExtractFieldTestRule.model_validate({**body, "type": "extract_field", "field_path": field_path})
        except ValidationError as exc:
            first = exc.errors()[0]
            loc = ".".join(str(part) for part in first.get("loc", ()))
            findings.append(LintFinding("rules.invalid", where, f"{loc}: {first.get('msg')}"))
            continue
        try:
            tokens = parse_field_path(field_path)
        except ValueError as exc:
            findings.append(LintFinding("rules.path_invalid", where, str(exc)))
            continue
        # The auxiliary scorer pairs rows by dict keys across all parents.
        # A rule carrying a reading or location still needs a concrete path.
        match_by = (
            rule.structural is not None
            and rule.structural.startswith("match_by:")
            and len(parse_match_by_keys(rule.structural.split(":", 1)[1])) > 0
            and all(isinstance(token, str) for token in tokens)
            and (rule.evidence is None or len(rule.evidence) == 0)
            and len(rule.bboxes) == 0
            and rule.expected_value is None
        )
        node = _schema_node_at(root, tokens, match_by=match_by)
        if node is None:
            findings.append(
                LintFinding("rules.path_not_in_schema", where, "field_path does not resolve in data_schema")
            )
            continue  # a path the schema never declares cannot be in the GT either; report the root cause once
        if rule.evidence is not None and any(e.min is not None or e.max is not None for e in rule.evidence):
            # Value F1 grades primitive arrays as one cell, even when the
            # schema and reference both resolve an individual index.
            declared = node.get("type")
            types = declared if isinstance(declared, list) else [declared]
            if (
                len(tokens) == 0
                or isinstance(tokens[-1], int)
                or (declared is not None and "number" not in types and "integer" not in types)
            ):
                findings.append(LintFinding("rules.invalid", where, "numeric bounds require a numeric field"))
            elif any(e.numeric_bounds is not None for e in rule.evidence):
                reference = get_path(output, tokens, _ABSENT)
                if reference is not _ABSENT and not _covers_reference(rule.evidence, reference):
                    findings.append(
                        LintFinding(
                            "rules.reference_not_covered",
                            where,
                            f"expected_output value {reference!r} must match an exact reading or fall within a range",
                        )
                    )
        if output is not None and not _output_has_path(output, tokens, match_by=match_by):
            findings.append(
                LintFinding("rules.path_not_in_output", where, "field_path does not resolve in expected_output")
            )
    return findings


def _covers_reference(evidence: Sequence[FieldEvidence], reference: Any) -> bool:
    if not is_finite_number(reference):
        return False
    for entry in evidence:
        bounds = entry.numeric_bounds
        if bounds is not None:
            if bounds[0] <= reference <= bounds[1]:
                return True
        elif is_finite_number(value := entry.scoring_value) and value == reference:
            return True
    return False


def _output_has_path(output: object, tokens: Sequence[str | int], *, match_by: bool) -> bool:
    """True when the path exists in the ground truth, or dead-ends at a null
    ancestor (an absent optional object/array whose leaves are vacuously null)."""
    cursor = output
    for index, token in enumerate(tokens):
        if cursor is None:
            return True
        if match_by and isinstance(cursor, list):
            return all(_output_has_path(row, tokens[index:], match_by=True) for row in cursor)
        if isinstance(token, int):
            if not isinstance(cursor, list) or not 0 <= token < len(cursor):
                return False
            cursor = cursor[token]
        else:
            if not isinstance(cursor, dict) or token not in cursor:
                return False
            cursor = cursor[token]
    return True


# ---------------------------------------------------------------------------
# schema navigation


def _schema_node_at(
    node: Mapping[str, object],
    tokens: Sequence[str | int],
    *,
    match_by: bool,
) -> Mapping[str, object] | None:
    """The effective schema node a field path lands on, or None when the schema
    declares nothing there. Integer tokens descend into ``items``; string tokens
    into ``properties`` or a schema-valued ``additionalProperties``. A nested
    ``match_by`` path like ``entities.aliases`` implicitly crosses parent arrays."""
    crossed_array = False
    for token in tokens:
        while match_by and isinstance(items := node.get("items"), dict):
            node = effective_schema(items)
            crossed_array = True
        if isinstance(token, int):
            items = node.get("items")
            if not isinstance(items, dict):
                return None
            node = effective_schema(items)
            continue
        properties = node.get("properties")
        if isinstance(properties, Mapping) and token in properties:
            node = effective_schema(properties[token])
        elif isinstance(additional := node.get("additionalProperties"), dict):
            node = effective_schema(additional)
        else:
            return None
    if crossed_array and not isinstance(node.get("items"), dict):
        return None
    return node
