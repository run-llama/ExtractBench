"""Non-LlamaCloud providers receive the document under a random basename.

The dataset filename (``acme_invoice_2024.pdf``) is visible to a hosted model and
to agent-style providers in their prompt, so it is replaced by a same-content
staged file with a neutral random name. The saved request keeps the benchmark
path so results still pair with their test case.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from pathlib import Path

import pytest

from extract_bench.inference.providers.base import Provider
from extract_bench.inference.runner import EXTERNAL_FILENAME_STEMS, InferenceRunner
from extract_bench.schemas.pipeline import PipelineSpec
from extract_bench.schemas.pipeline_io import InferenceRequest, InferenceResult, RawInferenceResult
from extract_bench.schemas.product import ProductType


class _RecordingProvider(Provider):
    def __init__(self, provider_name: str) -> None:
        super().__init__(provider_name)
        self.seen_requests: list[InferenceRequest] = []

    def run_inference(self, pipeline: PipelineSpec, request: InferenceRequest) -> RawInferenceResult:
        self.seen_requests.append(request)
        return RawInferenceResult(
            request=request,
            pipeline=pipeline,
            pipeline_name=pipeline.pipeline_name,
            product_type=pipeline.product_type,
            raw_output={"content": Path(request.source_file_path).read_text()},
            started_at=datetime.now(),
            completed_at=datetime.now(),
            latency_in_ms=0,
        )

    def normalize(self, raw_result: RawInferenceResult) -> InferenceResult:  # pragma: no cover - unused here
        raise NotImplementedError


@pytest.mark.parametrize(
    ("provider_name", "config", "randomize"),
    [
        ("llamaextract_v2", {}, False),
        ("openai_extract", {}, True),
        ("openai_extract", {"randomize_external_filename": False}, False),
    ],
)
def test_only_external_providers_without_an_opt_out_receive_random_filenames(
    tmp_path: Path,
    provider_name: str,
    config: Mapping[str, bool],
    randomize: bool,
) -> None:
    source = tmp_path / "acme_invoice_2024.pdf"
    source.write_text("same bytes", encoding="utf-8")
    provider = _RecordingProvider(provider_name)
    pipeline = PipelineSpec(
        pipeline_name="p",
        provider_name=provider_name,
        product_type=ProductType.EXTRACT,
        config=dict(config),
    )
    request = InferenceRequest(example_id="g/doc", source_file_path=str(source), product_type=ProductType.EXTRACT)
    runner = InferenceRunner(provider, pipeline, tmp_path / "output", use_rich=False)
    try:
        raw = runner._run_provider_inference(request)
    finally:
        runner.shutdown()

    assert raw.raw_output["content"] == "same bytes"
    assert raw.request.source_file_path == str(source)
    assert raw.request.artifact_dir is None
    (provider_request,) = provider.seen_requests
    assert provider_request.artifact_dir == str(tmp_path / "output" / "traces")
    seen = Path(provider_request.source_file_path)
    if not randomize:
        assert seen == source
        return

    assert seen.suffix == ".pdf"
    assert seen.name != source.name
    assert "acme" not in seen.name
    assert any(stem in seen.name for stem in EXTERNAL_FILENAME_STEMS) or seen.stem.isalnum()
    assert not seen.parent.exists(), "staged directory must be cleaned up"
