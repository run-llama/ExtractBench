import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from extract_bench.inference.cost_contract import COST_COMPLETE, COST_USD, KNOWN_COST_USD, RAW_COST_COMPLETE
from extract_bench.inference.providers.extract.two_stage import Extraction, ParsedDocument, TwoStageExtractProvider
from extract_bench.inference.runner import InferenceRunner
from extract_bench.schemas.extract_output import FieldCitation
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest
from extract_bench.schemas.product import ProductType


@pytest.fixture
def request_and_pipeline(tmp_path: Path) -> tuple[InferenceRequest, PipelineSpec]:
    source = tmp_path / "document.txt"
    source.write_text("Invoice\f\fTotal 42", encoding="utf-8")
    request = InferenceRequest(
        example_id="invoice",
        source_file_path=str(source),
        product_type=ProductType.EXTRACT,
        schema_override={"type": "object", "properties": {"total": {"type": "integer"}}},
    )
    pipeline = PipelineSpec(
        pipeline_name="invoice_reader", provider_name="two_stage_extract", product_type=ProductType.EXTRACT
    )
    return request, pipeline


def parse(path: Path) -> ParsedDocument:
    return ParsedDocument(path.read_text(encoding="utf-8").split("\f"), cost_usd=0.25)


@pytest.mark.parametrize("price, subtotal, complete", [(0.5, 0.75, True), (0.0, 0.25, True), (None, 0.25, False)])
def test_blank_pages_preserve_citation_numbers_and_unknown_cost_is_not_free(
    request_and_pipeline: tuple[InferenceRequest, PipelineSpec],
    price: float | None,
    subtotal: float,
    complete: bool,
) -> None:
    request, pipeline = request_and_pipeline

    def extract(text: str, schema: Mapping[str, object]) -> Extraction:
        assert "<!-- Page 3 -->\n\nTotal 42" in text
        assert schema == request.schema_override
        return Extraction({"total": 42}, price, (FieldCitation(field_path="total", page=3),))

    result = TwoStageExtractProvider(parse, extract).run_inference_normalized(pipeline, request)
    assert result.output.extracted_data == {"total": 42}
    assert result.output.field_citations[0].page == 3
    assert result.raw_output[COST_USD] == subtotal
    assert result.raw_output[RAW_COST_COMPLETE] is complete


def test_runner_preserves_parse_charge_when_extraction_fails(
    request_and_pipeline: tuple[InferenceRequest, PipelineSpec],
    tmp_path: Path,
) -> None:
    request, pipeline = request_and_pipeline

    def fail(_text: str, _schema: Mapping[str, object]) -> Extraction:
        raise RuntimeError("model unavailable")

    runner = InferenceRunner(TwoStageExtractProvider(parse, fail), pipeline, tmp_path)
    with pytest.raises(RuntimeError, match="model unavailable"):
        runner._run_provider_inference(request)
    bill = json.loads((tmp_path / "invoice.cost.json").read_text(encoding="utf-8"))
    assert bill[KNOWN_COST_USD] == 0.25
    assert bill[COST_COMPLETE] is False
