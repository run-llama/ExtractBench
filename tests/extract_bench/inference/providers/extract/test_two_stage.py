import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from extract_bench.inference.cost_accounting import preserve_cost_on_error, record_response_cost
from extract_bench.inference.cost_contract import COST_COMPLETE, COST_USD, KNOWN_COST_USD, RAW_COST_COMPLETE
from extract_bench.inference.limits import ExecutionBudget
from extract_bench.inference.providers.base import ProviderConfigError, ProviderPermanentError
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
        pipeline_name="invoice_reader",
        provider_name="two_stage_extract",
        product_type=ProductType.EXTRACT,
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


@pytest.mark.parametrize("failure", ["unavailable", "billing_event", "error_bill"])
def test_runner_preserves_parse_charge_when_extraction_fails(
    failure: str,
    request_and_pipeline: tuple[InferenceRequest, PipelineSpec],
    tmp_path: Path,
) -> None:
    request, pipeline = request_and_pipeline

    def fail(_text: str, _schema: Mapping[str, object]) -> Extraction:
        if failure == "billing_event":
            record_response_cost(0.4, {})
            return Extraction({}, 0.4)
        if failure == "error_bill":
            with preserve_cost_on_error({COST_USD: 0.4}):
                raise ProviderPermanentError("invalid model response")
        raise RuntimeError("model unavailable")

    runner = InferenceRunner(TwoStageExtractProvider(parse, fail), pipeline, tmp_path)
    expected = RuntimeError if failure == "unavailable" else ProviderConfigError
    with pytest.raises(expected):
        runner._run_provider_inference(request)
    bill = json.loads((tmp_path / "invoice.cost.json").read_text(encoding="utf-8"))
    assert bill[KNOWN_COST_USD] == 0.25
    assert bill[COST_COMPLETE] is False


@pytest.mark.parametrize("price", [-1.0, float("nan")])
def test_invalid_parse_cost_stops_before_paid_extraction(
    request_and_pipeline: tuple[InferenceRequest, PipelineSpec],
    price: float,
) -> None:
    request, pipeline = request_and_pipeline
    provider = TwoStageExtractProvider(
        lambda _: ParsedDocument(["Invoice"], price),
        lambda *_: pytest.fail("invalid parse charge should stop extraction"),
    )
    with pytest.raises(ValueError, match="finite nonnegative"):
        provider.run_inference(pipeline, request)


def test_cancelled_extraction_cannot_return_a_prediction(
    request_and_pipeline: tuple[InferenceRequest, PipelineSpec],
) -> None:
    request, pipeline = request_and_pipeline
    budget = ExecutionBudget()

    def extract(_text: str, _schema: Mapping[str, object]) -> Extraction:
        budget.cancel()
        return Extraction({"total": 42}, 0.4)

    with budget.activate(), pytest.raises(ProviderPermanentError, match="deadline"):
        TwoStageExtractProvider(parse, extract).run_inference_normalized(pipeline, request)
