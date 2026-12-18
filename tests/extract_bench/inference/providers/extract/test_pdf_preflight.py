"""Exercise verified PDF selection and the preparation cache."""

import hashlib
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pypdf", reason="runners extra required")

from extract_bench.data.pdf_preflight import (
    PDF_PREFLIGHT_DIR_ENV,
    PDF_PREFLIGHT_METADATA,
    PdfPreflightRecord,
    prepare_pdf,
)
from extract_bench.inference.providers.extract.input_fitting import fit_input


def test_pdf_preflight_passes_through_small_files_and_rejects_tampered_copies(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "original.pdf"
    source.write_bytes(b"original document")
    candidate_bytes = b"smaller"
    original_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    cache_dir = tmp_path / "cache"
    entry = cache_dir / original_hash
    entry.mkdir(parents=True)
    candidate = entry / "document.pdf"
    candidate.write_bytes(candidate_bytes)
    record = PdfPreflightRecord(
        source_sha256=original_hash,
        source_bytes=source.stat().st_size,
        prepared_sha256=hashlib.sha256(candidate_bytes).hexdigest(),
        prepared_bytes=len(candidate_bytes),
        pages=1,
        render_dpi=150,
        arithmetic_jpeg=False,
        qpdf_version="test",
        pymupdf_version="test",
        jpegtran_version=None,
    )
    (entry / "manifest.json").write_text(record.model_dump_json(), encoding="utf-8")
    monkeypatch.setenv(PDF_PREFLIGHT_DIR_ENV, str(cache_dir))
    sent = []

    def send(schema: dict[str, Any], path: Path, compact: bool) -> dict[str, Any]:
        sent.append(path)
        return {"data": {}}

    ordinary = fit_input({}, source, send, pdf_max_bytes=source.stat().st_size)
    assert sent == [source]
    assert PDF_PREFLIGHT_METADATA not in ordinary

    oversized = fit_input({}, source, send, pdf_max_bytes=len(candidate_bytes), fit_rejected_input=False)
    assert sent == [source, candidate]
    assert oversized[PDF_PREFLIGHT_METADATA]["prepared_sha256"] == record.prepared_sha256

    candidate.write_bytes(b"altered")
    with pytest.raises(ValueError, match="hash or size check"):
        fit_input({}, source, send, pdf_max_bytes=len(candidate_bytes))
    assert sent == [source, candidate]


def test_prepare_pdf_caches_verified_copy_and_preserves_the_source(tmp_path: Path) -> None:
    pikepdf = pytest.importorskip("pikepdf", reason="pdf-preflight extra required")
    pytest.importorskip("fitz", reason="pdf-preflight extra required")
    source = tmp_path / "original.pdf"
    with pikepdf.Pdf.new() as pdf:
        page = pdf.add_blank_page(page_size=(100, 100))
        page.Contents = pikepdf.Stream(pdf, b"0 0 40 40 re f\n" + b"q Q\n" * 5000)
        pdf.save(source, compress_streams=False)

    original = source.read_bytes()
    max_bytes = len(original) // 2
    cache_dir = tmp_path / "cache"
    prepared = prepare_pdf(source, cache_dir, max_bytes)

    assert prepared is not None
    assert prepared.path.stat().st_size < max_bytes
    assert source.read_bytes() == original
    assert prepared.record.pages == 1

    reused = prepare_pdf(source, cache_dir, max_bytes)
    assert reused == prepared
