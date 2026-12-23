"""Exercise lossless PDF preparation during an inference attempt."""

import hashlib
import shutil
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pypdf", reason="openai, google, or runners extra required")
pytest.importorskip("pypdfium2", reason="openai, google, or runners extra required")

from PIL import Image
from pypdf import PdfReader

from extract_bench.data.pdf_preflight import PDF_PREFLIGHT_METADATA, _verify_pages, prepare_pdf
from extract_bench.inference.limits import ExecutionBudget
from extract_bench.inference.providers.base import ProviderPermanentError
from extract_bench.inference.providers.extract.input_fitting import fit_input

pikepdf = pytest.importorskip("pikepdf", reason="openai, google, or runners extra required")


@pytest.fixture
def compressible_pdf(tmp_path: Path) -> Path:
    source = tmp_path / "original.pdf"
    with pikepdf.Pdf.new() as pdf:
        for _ in range(2):
            page = pdf.add_blank_page(page_size=(100, 100))
            page.Contents = pikepdf.Stream(pdf, b"0 0 40 40 re f\n" + b"q Q\n" * 5000)
        pdf.save(source, compress_streams=False)
    return source


@pytest.mark.parametrize("change", ["page count", "geometry", "invisible text", "pixels"])
def test_preflight_rejects_changes_after_the_first_page(compressible_pdf: Path, change: str) -> None:
    candidate = compressible_pdf.with_name("changed.pdf")
    with pikepdf.Pdf.open(compressible_pdf) as pdf:
        page = pdf.pages[1]
        match change:
            case "page count":
                del pdf.pages[1]
            case "geometry":
                page.CropBox = page.MediaBox
                page.MediaBox = [0, 0, 110, 100]
            case "invisible text":
                page.Resources.Font = pikepdf.Dictionary(
                    F1=pikepdf.Dictionary(
                        Type=pikepdf.Name.Font,
                        Subtype=pikepdf.Name.Type1,
                        BaseFont=pikepdf.Name.Helvetica,
                    ),
                )
                page.contents_add(b"BT /F1 10 Tf 3 Tr 5 70 Td (hidden) Tj ET")
            case "pixels":
                page.contents_add(b"60 60 10 10 re f")
        pdf.save(candidate)
    with pytest.raises(ValueError, match="page count" if change == "page count" else "page 2"):
        _verify_pages(compressible_pdf, candidate, ExecutionBudget())


@pytest.mark.skipif(shutil.which("jpegtran") is None, reason="requires libjpeg-turbo")
def test_arithmetic_jpeg_verification_preserves_the_upload(tmp_path: Path) -> None:
    source = tmp_path / "gradient.pdf"
    candidate = tmp_path / "compressed.pdf"
    Image.linear_gradient("L").save(source, format="PDF")
    # The gradient fits half the original size only with arithmetic coding.
    limit = source.stat().st_size // 2
    record = prepare_pdf(source, candidate, limit, ExecutionBudget(), allow_arithmetic=True)
    assert record is not None and record.arithmetic_jpeg
    assert candidate.stat().st_size <= limit
    assert hashlib.sha256(candidate.read_bytes()).hexdigest() == record.prepared_sha256


def test_pdf_is_prepared_fresh_for_each_oversized_request(compressible_pdf: Path) -> None:
    source = compressible_pdf
    original = source.read_bytes()
    sent = []

    def send(schema: dict[str, Any], path: Path, compact: bool) -> dict[str, Any]:
        assert len(PdfReader(path).pages) == 2
        sent.append((path, hashlib.sha256(path.read_bytes()).hexdigest()))
        return {"data": {}}

    ordinary = fit_input({}, source, send, pdf_max_bytes=len(original))
    assert sent[0][0] == source
    assert PDF_PREFLIGHT_METADATA not in ordinary

    for _ in range(2):
        result = fit_input({}, source, send, pdf_max_bytes=len(original) // 2)
        assert result[PDF_PREFLIGHT_METADATA]["prepared_sha256"] == sent[-1][1]
        assert result[PDF_PREFLIGHT_METADATA]["prepared_bytes"] <= len(original) // 2
        assert not sent[-1][0].exists()

    assert sent[1][0] != sent[2][0]
    assert sent[1][1] == sent[2][1]
    assert source.read_bytes() == original


def test_pdf_that_cannot_meet_documented_byte_limit_is_never_uploaded(compressible_pdf: Path) -> None:
    def send(schema: dict[str, Any], path: Path, compact: bool) -> dict[str, Any]:
        pytest.fail("An oversized PDF reached the transport.")

    with pytest.raises(ProviderPermanentError, match="could not meet the 1-byte limit"):
        fit_input({}, compressible_pdf, send, pdf_max_bytes=1)


class _SizeRejectionError(Exception):
    status_code = 400


@pytest.mark.parametrize(
    ("message", "preflight_first", "attempts"),
    [
        ("File size exceeds the allowed limit", False, ("original.pdf", "document.pdf")),
        ("Request too large for the context window", False, ("original.pdf",)),
        ("File size exceeds the allowed limit", True, ("document.pdf",)),
    ],
)
def test_pdf_retries_once_for_byte_rejection_on_full_document_routes(
    compressible_pdf: Path, message: str, preflight_first: bool, attempts: tuple[str, ...]
) -> None:
    sent = []

    def send(schema: dict[str, Any], path: Path, compact: bool) -> dict[str, Any]:
        sent.append(path)
        raise _SizeRejectionError(message)

    source_bytes = compressible_pdf.stat().st_size
    with pytest.raises(_SizeRejectionError, match=message):
        fit_input(
            {},
            compressible_pdf,
            send,
            pdf_max_bytes=source_bytes // 2 if preflight_first else source_bytes,
            retry_pdf_compression=True,
            fit_rejected_input=False,
        )
    assert tuple(path.name for path in sent) == attempts
    assert all(not path.exists() for path in sent if path != compressible_pdf)


def test_pdf_byte_rejection_after_page_reduction_keeps_the_reduced_input(compressible_pdf: Path) -> None:
    sent = []

    def send(schema: dict[str, Any], path: Path, compact: bool) -> dict[str, Any]:
        sent.append(path.name)
        if path == compressible_pdf:
            raise _SizeRejectionError("Document contains too many pages")
        raise _SizeRejectionError("File size exceeds the allowed limit")

    with pytest.raises(_SizeRejectionError, match="File size exceeds"):
        fit_input({}, compressible_pdf, send, retry_pdf_compression=True)
    assert sent == ["original.pdf", "first-1.pdf"]
