"""Losslessly repack a PDF within an extraction attempt."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

if TYPE_CHECKING:
    import pikepdf

    from extract_bench.inference.limits import ExecutionBudget

PDF_PREFLIGHT_METADATA = "pdf_preflight"
FIFTY_MB = 50_000_000
_RENDER_DPI = 150


class PdfPreflightRecord(BaseModel):
    version: Literal[1] = 1
    source_sha256: str
    source_bytes: int
    prepared_sha256: str
    prepared_bytes: int
    pages: int
    render_dpi: int
    arithmetic_jpeg: bool
    qpdf_version: str
    pymupdf_version: str
    jpegtran_version: str | None
    elapsed_ms: float


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _optimize_jpeg_streams(
    images: Sequence[pikepdf.Stream],
    jpegtran: str,
    budget: ExecutionBudget,
    *,
    arithmetic: bool,
) -> None:
    import pikepdf

    methods = (
        (("-arithmetic",), ("-arithmetic", "-progressive"))
        if arithmetic
        else (
            ("-optimize",),
            ("-progressive",),
        )
    )
    for obj in images:
        original = obj.read_raw_bytes()
        smallest = original
        for method in methods:
            result = subprocess.run(
                [jpegtran, "-strict", "-copy", "all", *method],
                input=original,
                capture_output=True,
                timeout=min(90, budget.remaining()),
                check=True,
            )
            if len(result.stdout) < len(smallest):
                smallest = result.stdout
        if smallest is not original:
            decode_parms = obj.get("/DecodeParms")
            if decode_parms is not None and not isinstance(decode_parms, (pikepdf.Dictionary, pikepdf.Array)):
                raise ValueError("JPEG stream has unsupported PDF decode parameters.")
            obj.write(smallest, filter=pikepdf.Name.DCTDecode, decode_parms=decode_parms)


def _verify_pages(original: Path, candidate: Path, budget: ExecutionBudget) -> int:
    import fitz

    with fitz.open(original) as source, fitz.open(candidate) as prepared:
        if len(source) != len(prepared):
            raise ValueError("PDF preflight changed the page count.")
        for before, after in zip(source, prepared, strict=True):
            budget.remaining()
            if (
                (before.mediabox, before.cropbox, before.rotation) != (after.mediabox, after.cropbox, after.rotation)
                or before.get_text() != after.get_text()
                or before.get_pixmap(dpi=_RENDER_DPI).digest != after.get_pixmap(dpi=_RENDER_DPI).digest
            ):
                raise ValueError(f"PDF preflight changed page {before.number + 1} geometry, text, or rendered pixels.")
        return len(source)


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
        import fitz
        import pikepdf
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
        arithmetic_jpeg = False
        jpegtran_version = None
        budget.remaining()
        pdf.save(candidate, **save_options)
        images = (
            [
                obj
                for obj in pdf.objects
                if isinstance(obj, pikepdf.Stream)
                and obj.get("/Subtype") == pikepdf.Name.Image
                and obj.get("/Filter") == pikepdf.Name.DCTDecode
            ]
            if candidate.stat().st_size > max_bytes
            else []
        )
        if len(images) > 0:
            jpegtran = shutil.which("jpegtran")
            if jpegtran is None:
                raise ValueError("Install libjpeg-turbo's jpegtran to optimize embedded JPEGs.")
            version = subprocess.run(
                [jpegtran, "-version"], capture_output=True, text=True, timeout=min(10, budget.remaining()), check=True
            )
            jpegtran_version = (version.stdout + version.stderr).strip()
            _optimize_jpeg_streams(images, jpegtran, budget, arithmetic=False)
            pdf.save(candidate, **save_options)
            if candidate.stat().st_size > max_bytes and allow_arithmetic:
                _optimize_jpeg_streams(images, jpegtran, budget, arithmetic=True)
                pdf.save(candidate, **save_options)
                arithmetic_jpeg = True

        candidate_bytes = candidate.stat().st_size
        if candidate_bytes > max_bytes:
            return None
        pages = _verify_pages(source, candidate, budget)
        if source.stat().st_size != source_bytes or _sha256(source) != source_hash:
            raise ValueError("Source PDF changed during preflight.")
        return PdfPreflightRecord(
            source_sha256=source_hash,
            source_bytes=source_bytes,
            prepared_sha256=_sha256(candidate),
            prepared_bytes=candidate_bytes,
            pages=pages,
            render_dpi=_RENDER_DPI,
            arithmetic_jpeg=arithmetic_jpeg,
            qpdf_version=pikepdf.__libqpdf_version__,
            pymupdf_version=fitz.__version__,
            jpegtran_version=jpegtran_version,
            elapsed_ms=(time.monotonic() - started) * 1000,
        )
