from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pypdf", reason="dev and runners extras required")

from extract_bench.inference.pipelines import get_pipeline, list_pipelines
from extract_bench.inference.providers.extract.agent_evidence import (
    AgentEvidence,
    LocationModeValues,
    agent_evidence_instruction,
    citations_from_agent_file,
    read_agent_citations_file,
)
from extract_bench.inference.providers.extract.claude_code_extract import ClaudeCodeExtractProvider
from extract_bench.inference.providers.extract.cli_harness import AGENTS
from extract_bench.inference.providers.extract.codex_code_extract import CodexCodeExtractProvider
from extract_bench.inference.providers.registry import create_provider
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest
from extract_bench.schemas.product import ProductType


def test_every_agent_offers_three_distinct_output_contracts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_GEMINI_API_KEY", "test")
    agents = {name for name in list_pipelines() if get_pipeline(name).provider_name in AGENTS}
    bases = {name.removesuffix("_grounding_confidence").removesuffix("_grounding") for name in agents}
    for base in bases:
        for suffix in ("", "_grounding", "_grounding_confidence"):
            name = base + suffix
            assert name in agents
            pipeline = get_pipeline(name).model_copy(deep=True)
            pipeline.config["api_key"] = "test"
            provider = create_provider(pipeline)
            prompt = provider._build_prompt({"type": "object"}, "input.pdf")
            assert ("citations.json" in prompt) == (suffix != ""), name
            assert ('"bbox"' in prompt) == (suffix != ""), name
            assert ('"confidence"' in prompt) == suffix.endswith("_confidence"), name


@pytest.mark.parametrize("provider_class", [ClaudeCodeExtractProvider, CodexCodeExtractProvider])
def test_evidence_prompt_only_adds_the_shared_citation_rule(provider_class: type) -> None:
    name = "claude_code_extract" if provider_class is ClaudeCodeExtractProvider else "codex_code_extract"
    base = provider_class(name, {})
    evidence = provider_class(name, {"evidence_mode": True})
    schema = {"type": "object", "properties": {"invoice_number": {"type": "string"}}}

    assert evidence._build_prompt(schema, "input.pdf") == (
        base._build_prompt(schema, "input.pdf") + "\n" + agent_evidence_instruction()
    )


def test_citations_match_agent_sidecar_rules(tmp_path: Path) -> None:
    citations_path = tmp_path / "citations.json"
    assert read_agent_citations_file(citations_path) is None
    citations_path.write_text("invalid json")
    assert read_agent_citations_file(citations_path) is None

    entries = [
        {"field_path": "line_items[0].amount", "page": 2, "bbox": [0.1, 0.2, 0.3, 0.4]},
        {"field_path": "invoice_number", "page": 1, "bbox": [0.9, 0.1, 0.3, 0.1]},
        {"field_path": "date", "page": 1, "bbox": "bad"},
        {"field_path": "total", "bbox": [0.1, 0.2, 0.1, 0.1]},
        {"page": 1},
    ]
    citations_path.write_text(json.dumps(entries))
    citations, stats = citations_from_agent_file(read_agent_citations_file(citations_path))

    assert [citation.field_path for citation in citations] == [
        "line_items[0].amount",
        "invoice_number",
        "date",
    ]
    assert citations[0].bbox == [0.1, 0.2, 0.3, 0.4]
    assert citations[1].bbox == [0.9, 0.1, 0.1, 0.1]
    assert citations[2].bbox is None
    assert stats.as_dict() == {
        "cells": 4,
        "with_page": 3,
        "with_bbox": 2,
        "malformed_bbox": 1,
        "with_confidence": 0,
        "malformed_confidence": 0,
        "unwrapped_cells": 0,
        "cells_with_extra_keys": 0,
        "dropped_entries": 1,
        "envelope_missing_data": 0,
    }


@pytest.mark.parametrize("provider_class", [ClaudeCodeExtractProvider, CodexCodeExtractProvider])
@pytest.mark.parametrize(
    ("citations_content", "expected_citations"),
    [
        ('[{"field_path": "invoice_number", "page": 1, "bbox": [0.1, 0.2, 0.3, 0.1]}]', 1),
        ("invalid json", 0),
        (None, 0),
    ],
)
def test_evidence_reaches_normalized_output(
    provider_class: type,
    citations_content: str | None,
    expected_citations: int,
    agent_cli: Callable[..., dict[str, str]],
    tmp_path: Path,
) -> None:
    source = tmp_path / "invoice.png"
    source.write_bytes(b"image")

    def cli(url: str, *, workdir: Path, lines: list[str], outputs: list[str], **job: object) -> tuple[int, str]:
        assert "citations.json" in outputs
        (workdir / "output.json").write_text('{"invoice_number":"INV-1"}', encoding="utf-8")
        if citations_content is not None:
            (workdir / "citations.json").write_text(citations_content, encoding="utf-8")
        if provider_class is ClaudeCodeExtractProvider:
            lines.append('{"type":"result","subtype":"success","is_error":false,"total_cost_usd":0.01}')
        return 0, ""

    provider_name = "claude_code_extract" if provider_class is ClaudeCodeExtractProvider else "codex_code_extract"
    config = {**agent_cli(cli), "api_key": "test", "evidence_mode": True}
    provider = provider_class(provider_name, config)
    pipeline = PipelineSpec(
        pipeline_name="agent_evidence",
        provider_name=provider_name,
        product_type=ProductType.EXTRACT,
        config=config,
    )
    request = InferenceRequest(
        example_id="invoice",
        artifact_dir=str(tmp_path),
        source_file_path=str(source),
        product_type=ProductType.EXTRACT,
        schema_override={"type": "object", "properties": {"invoice_number": {"type": "string"}}},
    )

    raw = provider.run_inference(pipeline, request)
    result = provider.normalize(raw)

    assert isinstance(raw.started_at, datetime)
    assert result.output.extracted_data == {"invoice_number": "INV-1"}
    assert len(result.output.field_citations) == expected_citations
    assert raw.raw_output["evidence_stats"]["with_bbox"] == expected_citations
    if expected_citations:
        assert result.output.field_citations[0].bbox == [0.1, 0.2, 0.3, 0.1]


def test_codex_confidence_and_grounding_are_independent(
    agent_cli: Callable[..., dict[str, str]], tmp_path: Path
) -> None:
    from extract_bench.evaluation.metrics.extract.confidence_scoped.scoring import confidence_signals_by_path
    from extract_bench.evaluation.metrics.extract.unified_evidence_metric import ValueCell, index_citations

    box = [0.1, 0.2, 0.3, 0.1]
    data = {"plain": 1, "page": 2, "box": 3, "score": None, "scored_page": 5, "scored_box": 6}
    entries = [
        {"field_path": "page", "page": 1},
        {"field_path": "box", "page": 2, "bbox": box},
        {"field_path": "score", "confidence": 0},
        {"field_path": "scored_page", "confidence": 0.75, "page": 3},
        {"field_path": "scored_box", "confidence": 1, "page": 4, "bbox": box},
    ]

    def cli(url: str, *, workdir: Path, outputs: list[str], prompt: str, **job: object) -> tuple[int, str]:
        assert "citations.json" in outputs
        assert '"confidence"' in prompt
        (workdir / "output.json").write_text(json.dumps(data), encoding="utf-8")
        (workdir / "citations.json").write_text(json.dumps(entries), encoding="utf-8")
        return 0, ""

    pipeline = get_pipeline("codex_code_extract_gpt_6_luna_medium_grounding_confidence")
    provider = CodexCodeExtractProvider(
        pipeline.provider_name, {**pipeline.config, **agent_cli(cli), "api_key": "test"}
    )
    source = tmp_path / "invoice.png"
    source.write_bytes(b"image")
    request = InferenceRequest(
        example_id="invoice",
        artifact_dir=str(tmp_path),
        source_file_path=str(source),
        product_type=ProductType.EXTRACT,
        schema_override={"type": "object", "properties": {key: {"type": ["number", "null"]} for key in data}},
    )
    raw = provider.run_inference(pipeline, request)
    output = provider.normalize(raw).output
    assert output.extracted_data == data
    boxes, pages = index_citations(output.field_citations)
    assert set(boxes) == {"box", "scored_box"}
    assert pages == {"page": {1}, "box": {2}, "scored_page": {3}, "scored_box": {4}}
    cells = [ValueCell(key, key, True) for key in data]
    signals = confidence_signals_by_path(output.extracted_data, output.field_citations, cells)
    assert {key: score for key, (score, _) in signals.items()} == {"score": 0, "scored_page": 0.75, "scored_box": 1}
    assert raw.raw_output["evidence_stats"]["with_confidence"] == 3


@pytest.mark.parametrize("bad_score", [False, True, "0.8", None, -0.01, 1.01, float("nan"), float("inf"), 10**400])
def test_invalid_confidence_preserves_page(bad_score: object) -> None:
    citations, stats = citations_from_agent_file(
        [{"field_path": "amount", "page": 1, "confidence": bad_score}],
        mode=AgentEvidence(confidence=True),
    )
    assert citations[0].page == 1
    assert citations[0].confidence is None
    assert stats.malformed_confidence == 1


@pytest.mark.parametrize("bad_page", [None, True, 0, 1.5, float("inf")])
def test_box_without_valid_page_preserves_only_confidence(bad_page: object) -> None:
    citations, _ = citations_from_agent_file(
        [{"field_path": "amount", "page": bad_page, "bbox": [0, 0, 1, 1], "confidence": 0.2}],
        mode=AgentEvidence(confidence=True),
    )
    assert citations[0].confidence == 0.2
    assert citations[0].page is None
    assert citations[0].bbox is None


@pytest.mark.parametrize("location", LocationModeValues.all_values())
@pytest.mark.parametrize("confidence", [False, True])
def test_agent_only_requests_and_credits_selected_metadata(location: str, confidence: bool) -> None:
    provider = ClaudeCodeExtractProvider(
        "claude_code_extract", {"evidence_mode": location, "confidence_mode": confidence}
    )
    prompt = provider._build_prompt({"type": "object"}, "input.pdf")
    page = location != LocationModeValues.NONE
    box = location == LocationModeValues.BOX
    assert ("citations.json" in prompt) == (page or confidence)
    assert ('"confidence"' in prompt) == confidence
    assert ('"page"' in prompt) == page
    assert ('"bbox"' in prompt) == box
    if page and confidence:
        control = ClaudeCodeExtractProvider("claude_code_extract", {"evidence_mode": location})
        assert prompt.startswith(control._build_prompt({"type": "object"}, "input.pdf") + "\n")

    result: dict[str, Any] = {}
    provider._record_evidence(
        result,
        [{"field_path": "amount", "page": 1, "bbox": [0, 0, 1, 1], "confidence": 0.8}],
        source="test",
    )
    if not page and not confidence:
        assert "field_citations" not in result
        return
    [citation] = result["field_citations"]
    assert citation["page"] == (1 if page else None)
    assert citation["bbox"] == ([0, 0, 1, 1] if box else None)
    assert citation["confidence"] == (0.8 if confidence else None)
