"""Prepare and verify content-addressed PDF copies for provider file limits."""

from __future__ import annotations

import errno
import hashlib
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

if TYPE_CHECKING:
    import pikepdf

PDF_PREFLIGHT_DIR_ENV = "EXTRACT_BENCH_PDF_PREFLIGHT_DIR"
PDF_PREFLIGHT_METADATA = "pdf_preflight"
FIFTY_MB = 50_000_000
_RENDER_DPI = 150
_PDF_NAME = "document.pdf"
_MANIFEST_NAME = "manifest.json"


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


@dataclass(frozen=True)
class PreparedPdf:
    path: Path
    record: PdfPreflightRecord


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def find_prepared_pdf(source: Path, cache_dir: Path, max_bytes: int | None = None) -> PreparedPdf | None:
    """Verify a cached smaller copy, optionally for a known limit exceeded by the source."""
    if source.suffix.lower() != ".pdf":
        return None
    source_bytes = source.stat().st_size
    if max_bytes is not None and source_bytes <= max_bytes:
        return None
    source_hash = _sha256(source)
    entry = cache_dir / source_hash
    if not entry.exists():
        return None
    record = PdfPreflightRecord.model_validate_json((entry / _MANIFEST_NAME).read_text(encoding="utf-8"))
    candidate = entry / _PDF_NAME
    if (
        record.source_sha256 != source_hash
        or record.source_bytes != source_bytes
        or record.prepared_bytes >= source_bytes
        or record.prepared_bytes != candidate.stat().st_size
        or record.prepared_sha256 != _sha256(candidate)
    ):
        raise ValueError(f"PDF preflight cache entry failed its hash or size check: {entry}")
    if max_bytes is not None and record.prepared_bytes > max_bytes:
        raise ValueError(f"Prepared PDF exceeds {max_bytes} bytes. Use a separate preflight directory for this limit.")
    return PreparedPdf(candidate, record)


def _optimize_jpeg_streams(
    pdf: pikepdf.Pdf,
    jpegtran: str,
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
    for obj in pdf.objects:
        if not isinstance(obj, pikepdf.Stream) or obj.get("/Subtype") != pikepdf.Name.Image:
            continue
        if obj.get("/Filter") != pikepdf.Name.DCTDecode:
            continue
        original = obj.read_raw_bytes()
        smallest = original
        for method in methods:
            result = subprocess.run(
                [jpegtran, "-strict", "-copy", "all", *method],
                input=original,
                capture_output=True,
                timeout=90,
                check=True,
            )
            if len(result.stdout) < len(smallest):
                smallest = result.stdout
        if smallest is not original:
            decode_parms = obj.get("/DecodeParms")
            if decode_parms is not None and not isinstance(decode_parms, (pikepdf.Dictionary, pikepdf.Array)):
                raise ValueError("JPEG stream has unsupported PDF decode parameters.")
            obj.write(smallest, filter=pikepdf.Name.DCTDecode, decode_parms=decode_parms)


def _verify_pages(original: Path, candidate: Path) -> int:
    import fitz

    with fitz.open(original) as source, fitz.open(candidate) as prepared:
        if len(source) != len(prepared):
            raise ValueError("PDF preflight changed the page count.")
        for before, after in zip(source, prepared, strict=True):
            if (
                (before.mediabox, before.cropbox, before.rotation) != (after.mediabox, after.cropbox, after.rotation)
                or before.get_text() != after.get_text()
                or before.get_pixmap(dpi=_RENDER_DPI).digest != after.get_pixmap(dpi=_RENDER_DPI).digest
            ):
                raise ValueError(f"PDF preflight changed page {before.number + 1} geometry, text, or rendered pixels.")
        return len(source)


def prepare_pdf(
    source: Path,
    cache_dir: Path,
    max_bytes: int,
    *,
    allow_arithmetic: bool = False,
) -> PreparedPdf | None:
    """Cache a verified smaller copy. A PDF that already fits needs no cache entry."""
    if max_bytes <= 0 or source.suffix.lower() != ".pdf":
        raise ValueError("PDF preflight requires a .pdf source and a positive byte limit.")
    source_bytes = source.stat().st_size
    if source_bytes <= max_bytes:
        return None
    existing = find_prepared_pdf(source, cache_dir, max_bytes)
    if existing is not None:
        if existing.record.arithmetic_jpeg and not allow_arithmetic:
            raise ValueError("The cache entry uses arithmetic JPEG. Pass --allow_arithmetic to reuse it.")
        return existing

    try:
        import fitz
        import pikepdf
    except ImportError as error:
        raise ValueError("Install the pdf-preflight extra to prepare oversized PDFs.") from error

    source_hash = _sha256(source)
    entry = cache_dir / source_hash
    cache_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache_dir) as staging_dir, pikepdf.Pdf.open(source) as pdf:
        candidate = Path(staging_dir) / _PDF_NAME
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
        pdf.save(candidate, **save_options)
        if candidate.stat().st_size > max_bytes:
            jpegtran = shutil.which("jpegtran")
            if jpegtran is None:
                raise ValueError("Install libjpeg-turbo's jpegtran to optimize embedded JPEGs.")
            version = subprocess.run([jpegtran, "-version"], capture_output=True, text=True, timeout=10, check=True)
            jpegtran_version = (version.stdout + version.stderr).strip()
            _optimize_jpeg_streams(pdf, jpegtran, arithmetic=False)
            pdf.save(candidate, **save_options)
            if candidate.stat().st_size > max_bytes and allow_arithmetic:
                _optimize_jpeg_streams(pdf, jpegtran, arithmetic=True)
                pdf.save(candidate, **save_options)
                arithmetic_jpeg = True

        candidate_bytes = candidate.stat().st_size
        if candidate_bytes > max_bytes:
            raise ValueError(
                f"Lossless PDF preflight produced {candidate_bytes} bytes, above the {max_bytes}-byte limit."
            )
        pages = _verify_pages(source, candidate)
        if source.stat().st_size != source_bytes or _sha256(source) != source_hash:
            raise ValueError("Source PDF changed during preflight.")
        record = PdfPreflightRecord(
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
        )
        (Path(staging_dir) / _MANIFEST_NAME).write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
        try:
            Path(staging_dir).rename(entry)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
            existing = find_prepared_pdf(source, cache_dir, max_bytes)
            if existing is None or existing.record.prepared_sha256 != record.prepared_sha256:
                raise ValueError(
                    f"A different PDF preflight cache entry was published concurrently: {entry}"
                ) from error
            return existing
        return PreparedPdf(entry / _PDF_NAME, record)
