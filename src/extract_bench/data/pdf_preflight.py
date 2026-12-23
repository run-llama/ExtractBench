"""Losslessly repack a PDF within an extraction attempt."""

from __future__ import annotations

import hashlib
import io
import shutil
import subprocess
import threading
import time
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

if TYPE_CHECKING:
    import pikepdf
    import pypdfium2 as pdfium

    from extract_bench.inference.limits import ExecutionBudget

PDF_PREFLIGHT_METADATA = "pdf_preflight"
FIFTY_MB = 50_000_000
_RENDER_DPI = 150
# PDFium cannot serve concurrent calls, even for different documents.
_PDFIUM_LOCK = threading.Lock()


class PdfPreflightRecord(BaseModel):
    version: Literal[2] = 2
    source_sha256: str
    source_bytes: int
    prepared_sha256: str
    prepared_bytes: int
    pages: int
    render_dpi: int
    arithmetic_jpeg: bool
    qpdf_version: str
    pdfium_version: str
    pypdfium2_version: str
    jpegtran_version: str | None
    elapsed_ms: float


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _jpeg_streams(pdf: pikepdf.Pdf) -> list[pikepdf.Stream]:
    import pikepdf

    return [
        obj
        for obj in pdf.objects
        if isinstance(obj, pikepdf.Stream)
        and obj.get("/Subtype") == pikepdf.Name.Image
        and obj.get("/Filter") == pikepdf.Name.DCTDecode
    ]


def _rewrite_jpeg_streams(
    images: Sequence[pikepdf.Stream],
    jpegtran: str,
    budget: ExecutionBudget,
    *,
    mode: Literal["optimize", "arithmetic", "render"],
) -> None:
    import pikepdf

    methods = {
        "optimize": (("-optimize",), ("-progressive",)),
        "arithmetic": (("-arithmetic",), ("-arithmetic", "-progressive")),
        "render": (("-optimize",),),
    }[mode]
    for obj in images:
        original = obj.read_raw_bytes()
        selected = original
        for method in methods:
            result = subprocess.run(
                [jpegtran, "-strict", "-copy", "all", *method],
                input=original,
                capture_output=True,
                timeout=min(90, budget.remaining()),
                check=True,
            )
            if mode == "render" or len(result.stdout) < len(selected):
                selected = result.stdout
        if selected is not original:
            decode_parms = obj.get("/DecodeParms")
            if decode_parms is not None and not isinstance(decode_parms, (pikepdf.Dictionary, pikepdf.Array)):
                raise ValueError("JPEG stream has unsupported PDF decode parameters.")
            obj.write(selected, filter=pikepdf.Name.DCTDecode, decode_parms=decode_parms)


def _page_signature(page: pikepdf.Page, rendered: pdfium.PdfPage) -> tuple[object, ...]:
    # QPDF resolves inherited page boxes. PDFium uses 1/72 inch per unit regardless of /UserUnit.
    unit = float(page.obj.get("/UserUnit", 1))
    with closing(rendered.get_textpage()) as text:
        content = text.get_text_bounded(errors="strict")
    with closing(rendered.render(scale=unit * _RENDER_DPI / 72)) as bitmap:
        return (
            tuple(page.mediabox),
            tuple(page.cropbox),
            rendered.get_rotation(),
            unit,
            content,
            bitmap.width,
            bitmap.height,
            hashlib.sha256(bitmap.buffer).digest(),
        )


def _verify_pages(
    original: Path,
    candidate: Path,
    budget: ExecutionBudget,
    *,
    arithmetic_decoder: str | None = None,
) -> int:
    import pikepdf
    import pypdfium2 as pdfium

    with pikepdf.Pdf.open(original) as source, pikepdf.Pdf.open(candidate) as prepared:
        render_input: Path | bytes = candidate
        if arithmetic_decoder is not None:
            # PDFium renders arithmetic JPEGs as black images. Recode the saved candidate's
            # DCT coefficients to Huffman coding for rendering only, preserving the upload.
            _rewrite_jpeg_streams(_jpeg_streams(prepared), arithmetic_decoder, budget, mode="render")
            buffer = io.BytesIO()
            prepared.save(buffer)
            render_input = buffer.getvalue()

        with _PDFIUM_LOCK, pdfium.PdfDocument(original) as before, pdfium.PdfDocument(render_input) as after:
            if not len(source.pages) == len(prepared.pages) == len(before) == len(after):
                raise ValueError("PDF preflight changed the page count.")
            before.init_forms()
            after.init_forms()
            for index in range(len(before)):
                budget.remaining()
                with closing(before[index]) as left, closing(after[index]) as right:
                    if _page_signature(source.pages[index], left) != _page_signature(prepared.pages[index], right):
                        raise ValueError(f"PDF preflight changed page {index + 1} geometry, text, or rendered pixels.")
            budget.remaining()
            return len(before)


def prepare_pdf(
    source: Path,
    candidate: Path,
    max_bytes: int,
    budget: ExecutionBudget,
    *,
    allow_arithmetic: bool = False,
) -> PdfPreflightRecord | None:
    """Write and verify a smaller PDF in the caller's temporary directory."""
    started = time.monotonic()
    source_bytes = source.stat().st_size
    if source.suffix.lower() != ".pdf" or not 0 < max_bytes < source_bytes:
        raise ValueError("PDF preflight requires a .pdf source and a smaller positive byte limit.")

    try:
        import pikepdf
        import pypdfium2 as pdfium
    except ImportError as error:
        raise ValueError("Install the openai, google, or runners extra to compress PDFs.") from error

    source_hash = _sha256(source)
    with pikepdf.Pdf.open(source) as pdf:
        if pdf.is_encrypted or any(isinstance(obj, pikepdf.Dictionary) and "/ByteRange" in obj for obj in pdf.objects):
            raise ValueError("PDF preflight requires an unencrypted, unsigned PDF.")

        pikepdf.settings.set_flate_compression_level(9)
        save_options: dict[str, Any] = {
            "recompress_flate": True,
            "object_stream_mode": pikepdf.ObjectStreamMode.generate,
            "deterministic_id": True,
            "fix_metadata_version": False,
        }
        arithmetic_decoder = None
        jpegtran_version = None
        budget.remaining()
        pdf.save(candidate, **save_options)
        images = _jpeg_streams(pdf) if candidate.stat().st_size > max_bytes else []
        if len(images) > 0:
            jpegtran = shutil.which("jpegtran")
            if jpegtran is None:
                raise ValueError("Install libjpeg-turbo's jpegtran to optimize embedded JPEGs.")
            version = subprocess.run(
                [jpegtran, "-version"], capture_output=True, text=True, timeout=min(10, budget.remaining()), check=True
            )
            jpegtran_version = (version.stdout + version.stderr).strip()
            _rewrite_jpeg_streams(images, jpegtran, budget, mode="optimize")
            pdf.save(candidate, **save_options)
            if candidate.stat().st_size > max_bytes and allow_arithmetic:
                _rewrite_jpeg_streams(images, jpegtran, budget, mode="arithmetic")
                pdf.save(candidate, **save_options)
                arithmetic_decoder = jpegtran

        candidate_bytes = candidate.stat().st_size
        if candidate_bytes > max_bytes:
            return None
        pages = _verify_pages(source, candidate, budget, arithmetic_decoder=arithmetic_decoder)
        if source.stat().st_size != source_bytes or _sha256(source) != source_hash:
            raise ValueError("Source PDF changed during preflight.")
        return PdfPreflightRecord(
            source_sha256=source_hash,
            source_bytes=source_bytes,
            prepared_sha256=_sha256(candidate),
            prepared_bytes=candidate_bytes,
            pages=pages,
            render_dpi=_RENDER_DPI,
            arithmetic_jpeg=arithmetic_decoder is not None,
            qpdf_version=pikepdf.__libqpdf_version__,
            pdfium_version=str(pdfium.PDFIUM_INFO),
            pypdfium2_version=str(pdfium.PYPDFIUM_INFO),
            jpegtran_version=jpegtran_version,
            elapsed_ms=(time.monotonic() - started) * 1000,
        )
