"""Load schema-guided extraction cases from document sidecars."""

import json
import logging
from pathlib import Path
from typing import Any

from extract_bench.test_cases.extract_field_paths import (
    validate_rules_match_expected_output,
)
from extract_bench.test_cases.schema import ExtractTestCase, TestCase

logger = logging.getLogger(__name__)


# Supported file extensions for input files
SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".jfif", ".docx"}

# When several supported files share one stem in the same directory (an input plus
# a derived artifact saved alongside it, e.g. `<stem>.pdf` and `<stem>.png`), they
# collide on test_id AND on `<stem>.test.json`, so every downstream layer that keys
# on test_id — result files, evaluation — silently races on which twin wins.
# Discovery therefore keeps exactly one file per stem, by this priority (lower index
# wins): document formats first, images next.
_STEM_TWIN_PRIORITY = (
    ".pdf",
    ".docx",
    ".png",
    ".jpg",
    ".jpeg",
    ".jfif",
)


def _dedupe_stem_twins(files: list[Path]) -> list[Path]:
    """Keep one file per (parent, stem), preferring canonical input formats.

    ``files`` must already be filtered to supported, non-test.json candidates.
    Preserves the input order of surviving files; warns whenever twins are
    dropped so a dataset carrying sibling artifacts is visible in run logs.
    """
    by_stem: dict[tuple[Path, str], list[Path]] = {}
    order: list[tuple[Path, str]] = []
    for f in files:
        key = (f.parent, f.stem)
        if key not in by_stem:
            by_stem[key] = []
            order.append(key)
        by_stem[key].append(f)

    def priority(f: Path) -> tuple[int, str]:
        suffix = f.suffix.lower()
        rank = _STEM_TWIN_PRIORITY.index(suffix) if suffix in _STEM_TWIN_PRIORITY else len(_STEM_TWIN_PRIORITY)
        return (rank, f.name)

    kept: list[Path] = []
    for key in order:
        twins = by_stem[key]
        if len(twins) > 1:
            twins = sorted(twins, key=priority)
            skipped = ", ".join(f.name for f in twins[1:])
            print(
                f"  WARNING: {len(twins)} files share stem '{key[1]}' in {key[0].name}/ - "
                f"using {twins[0].name}, ignoring {skipped}"
            )
        kept.append(twins[0])
    return kept


def _is_artifact_dir(path: Path) -> bool:
    # `.v2.screenshots` is a flat screenshot twin; `.parse` is a per-doc parse
    # bundle (`<stem>.parse/`); and `.images` holds inline-image crops emitted by
    # a parser (`<stem>.pdf.images/`). They are per-doc artifacts, not test-group
    # dirs — without this guard a flat dataset that gains one flips `has_group_dirs`
    # and corrupts test_id grouping.
    name = path.name
    return name.endswith((".v2.screenshots", ".parse", ".images"))


def load_test_case(
    file_path: Path,
    test_json_path: Path | None = None,
    *,
    product_type_hint: str | None = None,
) -> TestCase | None:
    """
    Load a single test case for a specific file.

    :param file_path: Path to the input file (PDF, image, etc.)
    :param test_json_path: Optional path to test.json file. If None, looks for
                          `<file_stem>.test.json` in the same directory.
    :return: TestCase if found, None otherwise
    :raises ValueError: If test.json is invalid or missing required fields
    """
    if product_type_hint is not None and product_type_hint.lower() != "extract":
        raise ValueError("ExtractBench only loads extraction cases. Use ParseBench for parsing and layout.")
    file_path = Path(file_path).resolve()

    # Determine test.json path
    if test_json_path is None:
        test_json_path = file_path.parent / f"{file_path.stem}.test.json"
    else:
        test_json_path = Path(test_json_path).resolve()

    if not test_json_path.exists():
        return None

    # Load test.json
    try:
        with test_json_path.open(encoding="utf-8") as f:
            test_config: dict[str, Any] = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON in test file {test_json_path}: {e}") from e

    # Generate test_id: group/filename
    group = file_path.parent.name
    test_id = f"{group}/{file_path.stem}"

    # v0.2 _field_rules dict shape (one entry per leaf path) → list shape used by
    # the rest of the loader. Conflict policy: error if both _field_rules and
    # test_rules are present so the test author chooses one shape per file.
    field_rules_dict = test_config.get("_field_rules")
    raw_test_rules = test_config.get("test_rules")
    if field_rules_dict is not None and raw_test_rules is not None:
        raise ValueError(f"{test_json_path}: cannot specify both _field_rules and test_rules; choose one shape")
    test_rules: list[Any]
    if field_rules_dict is not None:
        if not isinstance(field_rules_dict, dict):
            raise ValueError(f"Invalid _field_rules in {test_json_path}: must be a dict keyed by field_path")
        converted: list[Any] = []
        for field_path_key, rule_body in field_rules_dict.items():
            if not isinstance(rule_body, dict):
                raise ValueError(
                    f"Invalid _field_rules entry for {field_path_key!r} in {test_json_path}: must be a dict"
                )
            entry = dict(rule_body)
            existing_type = entry.get("type")
            if existing_type not in (None, "extract_field"):
                raise ValueError(
                    f"_field_rules[{field_path_key!r}].type must be 'extract_field' "
                    f"(got {existing_type!r}) in {test_json_path}"
                )
            entry["type"] = "extract_field"
            entry["field_path"] = field_path_key
            converted.append(entry)
        test_rules = converted
    else:
        test_rules = raw_test_rules if raw_test_rules is not None else []
    if not isinstance(test_rules, list) or not all(isinstance(rule, dict) for rule in test_rules):
        raise ValueError(f"Invalid test_rules field in {test_json_path}: must be a list of objects")
    data_schema = test_config.get("data_schema")

    # Merge tags bidirectionally for compatibility:
    # - top-level test.json tags act as document-scoped tags
    # - those tags propagate into rules so existing rule-level filtering keeps working
    # - explicit per-rule tags bubble back up into the test case level
    # This keeps legacy datasets and reporting behavior stable while still allowing
    # top-level tags to carry document provenance.
    doc_tags = test_config.get("tags", [])
    if not isinstance(doc_tags, list):
        doc_tags = []
    for rule in test_rules:
        rule["tags"] = list(dict.fromkeys(doc_tags + rule.get("tags", [])))
    all_tags = list(dict.fromkeys(doc_tags + [t for rule in test_rules for t in rule.get("tags", [])]))

    if not isinstance(data_schema, dict) or len(data_schema) == 0:
        raise ValueError(f"EXTRACT requires data_schema in {test_json_path}")
    expected_output = test_config.get("expected_output")
    extract_case = ExtractTestCase(
        test_id=test_id,
        group=group,
        file_path=file_path,
        tags=all_tags,
        schema=data_schema,
        config=test_config.get("config"),
        expected_output=expected_output,
        test_rules=test_rules,
        **({"_schema_version": test_config["_schema_version"]} if "_schema_version" in test_config else {}),
    )

    # Only explicitly supplied legacy values can be checked for drift. Structural
    # and computed v0.2 rules may omit both evidence and expected_value; treating
    # their default None as a label can overwrite a parent array during inflation.
    extract_field_rules = [
        rule
        for rule in extract_case.get_extract_field_rules()
        if rule.evidence is None and "expected_value" in rule.model_fields_set
    ]
    if extract_field_rules and expected_output is not None:
        drifts = validate_rules_match_expected_output(extract_field_rules, expected_output)
        if drifts:
            logger.warning(
                "extract_field rules disagree with expected_output in %s (%d drifts, first 3: %s).",
                test_json_path,
                len(drifts),
                drifts[:3],
            )

    return extract_case


def load_test_cases(
    root_dir: Path,
    require_test_json: bool = False,
    product_type: str | None = None,
) -> list[TestCase]:
    """Load extraction cases from a flat directory or one directory per group."""
    if product_type is not None and product_type.lower() != "extract":
        raise ValueError("ExtractBench only loads extraction cases. Use ParseBench for parsing and layout.")
    root_dir = Path(root_dir).resolve()

    if not root_dir.exists():
        raise ValueError(f"Root directory does not exist: {root_dir}")

    if not root_dir.is_dir():
        raise ValueError(f"Path is not a directory: {root_dir}")

    test_cases: list[TestCase] = []
    standalone_test_files = list(root_dir.glob("*.test.json"))
    if len(standalone_test_files) > 0:
        has_source_files = any(
            f.suffix.lower() in SUPPORTED_EXTENSIONS
            for f in root_dir.iterdir()
            if f.is_file() and not f.name.endswith(".test.json")
        )
        if not has_source_files:
            # Load standalone test.json files
            for test_json_path in standalone_test_files:
                doc_name = test_json_path.stem.replace(".test", "")

                # Try to find actual PDF in common locations
                possible_pdf_paths = [
                    root_dir.parent / "pdfs" / f"{doc_name}.pdf",
                    root_dir.parent.parent / "pdfs" / f"{doc_name}.pdf",
                ]
                file_path = None
                for pdf_path in possible_pdf_paths:
                    if pdf_path.exists():
                        file_path = pdf_path
                        break
                if file_path is None:
                    # Use a placeholder path
                    file_path = root_dir / f"{doc_name}.pdf"

                # Use unified load_test_case function
                result = load_test_case(file_path, test_json_path, product_type_hint=product_type)
                if result is not None:
                    test_cases.append(result)
            test_cases.sort(key=lambda tc: tc.test_id)
            return test_cases

    # Check if directory has group subdirectories or is flat
    has_group_dirs = any(item.is_dir() and not _is_artifact_dir(item) for item in root_dir.iterdir())

    groups = [d for d in root_dir.iterdir() if d.is_dir() and not _is_artifact_dir(d)] if has_group_dirs else [root_dir]
    for group in groups:
        candidates = [
            path for path in sorted(group.iterdir()) if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
        for file_path in _dedupe_stem_twins(candidates):
            try:
                case = load_test_case(file_path)
                if case is None:
                    if require_test_json or product_type is not None:
                        raise ValueError(f"Missing test.json for {file_path}. EXTRACT requires schema from test.json")
                    continue
                test_cases.append(case)
            except ValueError as e:
                raise ValueError(f"Error loading test case for {file_path}: {e}") from e
            except OSError as e:
                print(f"  WARNING: Skipping {file_path.name}: {e}")
    return sorted(test_cases, key=lambda case: case.test_id)
