"""Fit rejected requests within the document deadline, before any model answer."""

import base64
import io
import json
import re
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

from extract_bench.data.pdf_preflight import PDF_PREFLIGHT_METADATA, prepare_pdf
from extract_bench.inference.limits import execution_budget
from extract_bench.inference.providers.base import ProviderError, ProviderPermanentError
from extract_bench.inference.providers.extract.direct_model_utils import IMAGE_EXTENSIONS

# Native files, parsed markdown, or one base64 PNG per page.
_Schema = dict[str, Any]

# Keep the same reduction schedule across hosted and self-hosted models.
_MAX_DOWNSCALE_ROUNDS = 4
_DROP_BEFORE_SCALE_PAGES = 16
_HUGE_SCHEMA_CHARS = 100_000
_MAX_SCHEMA_PRUNE_ROUNDS = 12
_PAGE_MARKER = re.compile(r"(?m)^<!-- Page [0-9]+ -->$")
_PAGE_LIMIT = re.compile(
    r"(?:at most|maximum of|up to|more than|limit of) (\d+) (?:image|page)"
    r"|limit the number of images per conversation to (\d+)",
    re.IGNORECASE,
)
_SIZE_ERROR = re.compile(
    r"context[_ ](?:length|window|limit)|maximum (?:model|sequence) length|too many (?:tokens|images|pages)"
    r"|(?:prompt|input|request|document|payload|file|image) (?:is )?too (?:long|large)"
    r"|(?:input token count|input length|request size|payload size|file size|image dimensions).{0,80}exceed"
    r"|exceeds? (?:the )?(?:maximum |max )?(?:input tokens?|token limit|number of (?:pages|images))"
    r"|prompt exceeds max length|image tokens exceed the request limit|request body: length limit exceeded"
    r"|file urls cannot be larger than|longer than the maximum|request entity too large|(?:page|image) limit exceeded"
    r"|(?:document|pdf) (?:has|contains) (?:too many|more than) [0-9]* ?pages",
    re.IGNORECASE,
)
_PDF_BYTE_SIZE_ERROR = re.compile(
    r"\b(?:file|payload|request(?: body| entity)?) (?:is )?too large\b"
    r"|\b(?:file|payload|request|pdf|document) size\b.{0,80}\bexceed(?:s|ed)?\b"
    r"|\bfile urls? cannot be larger than\b|\brequest body: length limit exceeded\b",
    re.IGNORECASE,
)
_CONTENT_LIMIT = re.compile(r"\b(?:tokens?|context[_ ](?:length|window|limit)|pages?|images?)\b", re.IGNORECASE)


def _status(exc: Exception) -> int | None:
    # Google GenAI exposes an integer code, OpenAI and Anthropic use status_code.
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "code", None)
    return status if isinstance(status, int) else None


def is_transient(exc: Exception) -> bool:
    """Only the runner retries transient faults. Token counts can contain HTTP-like digits."""
    status = _status(exc)
    if status is not None:
        return status in (408, 429) or 500 <= status < 600
    if isinstance(exc, TimeoutError) and str(exc) == "Document execution deadline exceeded":
        return False
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    message = str(exc).lower()
    return any(
        marker in message
        for marker in (
            "network",
            "connection",
            "timeout",
            "timed out",
            "rate limit",
            "rate_limit",
            "resource_exhausted",
            "enginecore",
            "internal server error",
            "internalservererror",
            "missing request",
            "terminated by signal",
            "lost track of input",
        )
    )


def is_size_error(exc: Exception) -> bool:
    if isinstance(exc, ProviderError):
        return False
    status = _status(exc)
    if status == 413:
        return True
    if status not in (None, 400, 422) or is_transient(exc):
        return False
    if getattr(exc, "code", None) in ("context_length_exceeded", "file_above_max_size"):
        return True
    message = str(exc)
    return _SIZE_ERROR.search(message) is not None or _PAGE_LIMIT.search(message) is not None


def _is_pdf_byte_size_rejection(exc: Exception) -> bool:
    if isinstance(exc, ProviderError):
        return False
    status = _status(exc)
    if status == 413:
        return True
    if status not in (400, 422) or getattr(exc, "code", None) == "context_length_exceeded":
        return False
    if getattr(exc, "code", None) in ("file_above_max_size", "file_too_large", "payload_too_large"):
        return True
    message = str(exc)
    return _PDF_BYTE_SIZE_ERROR.search(message) is not None and _CONTENT_LIMIT.search(message) is None


def _collect_refs(node: Any, out: set[str]) -> None:
    """Collect every ``#/$defs/<name>`` (or ``definitions``) target in a subtree."""
    if isinstance(node, dict):
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/"):
            out.add(ref.rsplit("/", 1)[-1])
        for v in node.values():
            _collect_refs(v, out)
    elif isinstance(node, list):
        for v in node:
            _collect_refs(v, out)


def _gc_defs(schema: dict[str, Any]) -> dict[str, Any]:
    """Drop ``$defs``/``definitions`` entries nothing reachable references.

    Extract schemas keep one shared definitions block, so pruning properties
    alone barely shrinks the payload — the definitions they pointed at stay
    behind. Resolve which are still reachable (transitively) and drop the rest.
    """
    out = dict(schema)
    for key in ("$defs", "definitions"):
        defs = out.get(key)
        if not isinstance(defs, dict) or len(defs) == 0:
            continue
        body = {k: v for k, v in out.items() if k not in ("$defs", "definitions")}
        reachable: set[str] = set()
        _collect_refs(body, reachable)
        frontier = list(reachable)
        while len(frontier) > 0:
            name = frontier.pop()
            target = defs.get(name)
            if target is None:
                continue
            found: set[str] = set()
            _collect_refs(target, found)
            for f in found - reachable:
                reachable.add(f)
                frontier.append(f)
        out[key] = {k: v for k, v in defs.items() if k in reachable}
    return out


def _prune_schema(schema: dict[str, Any]) -> dict[str, Any] | None:
    """Drop the trailing half of the schema's top-level properties.

    Some ground-truth schemas (full-coverage tax forms) serialize to more
    tokens than the whole context window, so the request can never fit no
    matter how the images are handled. Asking for fewer fields is the same
    bargain we already make with pages and output tokens: a partial
    extraction scores what it found instead of failing the document.
    Returns None when there is nothing left to prune.
    """
    props = schema.get("properties")
    if not isinstance(props, dict) or len(props) <= 1:
        return None
    keys = list(props)
    keep = keys[: max(1, len(keys) // 2)]
    pruned = dict(schema)
    pruned["properties"] = {k: props[k] for k in keep}
    required = schema.get("required")
    if isinstance(required, list):
        pruned["required"] = [r for r in required if r in keep]
    # Dropping properties orphans the definitions they referenced; without
    # this the payload barely shrinks.
    return _gc_defs(pruned)


def _resize(data: bytes) -> bytes:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        w, h = image.size
        size = (min(w, max(64, w * 3 // 4)), min(h, max(64, h * 3 // 4)))
        if size == image.size:
            return data
        buf = io.BytesIO()
        image.resize(size).save(buf, format="PNG")
        return buf.getvalue()


def _keep(count: int, limit: int | None) -> int:
    if limit is not None and 0 < limit < count:
        return limit
    return count * 3 // 4


def fit_input[Source: (Path, str, list[str])](
    schema: _Schema,
    source: Source,
    send: Callable[[_Schema, Source, bool], dict[str, Any]],
    *,
    inline_schema: bool = False,
    pdf_max_bytes: int | None = None,
    retry_pdf_compression: bool = False,
    allow_arithmetic_pdf: bool = False,
    fit_rejected_input: bool = True,
) -> dict[str, Any]:
    """Compress oversized PDFs within the request budget, then fit rejected input."""
    budget = execution_budget()
    current: Path | str | list[str] = source
    preflight = None
    pdf = source if isinstance(source, Path) and source.suffix.lower() == ".pdf" else None
    compact = False
    prune_rounds = scale_rounds = dropped = 0
    first_error = None
    pages_sent = None
    temp = None
    with ExitStack() as stack, budget.activate():
        if pdf is not None and pdf_max_bytes is not None and pdf.stat().st_size > pdf_max_bytes:
            temp = Path(stack.enter_context(TemporaryDirectory()))
            candidate = temp / "document.pdf"
            record = prepare_pdf(pdf, candidate, pdf_max_bytes, budget, allow_arithmetic=allow_arithmetic_pdf)
            if record is None:
                raise ProviderPermanentError(f"Lossless PDF compression could not meet the {pdf_max_bytes}-byte limit.")
            current = candidate
            preflight = record.model_dump()
        while True:
            budget.remaining()
            try:
                result = send(schema, cast(Source, current), compact)
                break
            except Exception as exc:
                # Only the original request can switch to a prepared copy. Any fitting
                # already underway keeps its current document and schema.
                if (
                    retry_pdf_compression
                    and preflight is None
                    and first_error is None
                    and pdf is not None
                    and _is_pdf_byte_size_rejection(exc)
                ):
                    budget.remaining()
                    temp = Path(stack.enter_context(TemporaryDirectory()))
                    candidate = temp / "document.pdf"
                    record = prepare_pdf(
                        pdf, candidate, pdf.stat().st_size - 1, budget, allow_arithmetic=allow_arithmetic_pdf
                    )
                    if record is not None:
                        current = candidate
                        preflight = record.model_dump()
                        first_error = str(exc)
                        continue
                if not fit_rejected_input or not is_size_error(exc):
                    if preflight is not None and isinstance(exc, ProviderError):
                        exc.debug_payload = {**(exc.debug_payload or {}), PDF_PREFLIGHT_METADATA: preflight}
                    raise
                budget.remaining()
                if first_error is None:
                    first_error = str(exc)
                match = _PAGE_LIMIT.search(str(exc))
                limit = int(match[1] or match[2]) if match is not None else None
                if limit is None and re.search(
                    r"too many (?:images|pages)|(?:page|image) limit exceeded", str(exc), re.IGNORECASE
                ):
                    limit = 0  # Count limit with no explicit maximum. Keep the usual page fraction.
                # A page limit cannot be solved by pruning the schema or resizing images.
                if limit is None and (compact or prune_rounds > 0 or len(json.dumps(schema)) > _HUGE_SCHEMA_CHARS):
                    if inline_schema and not compact:
                        compact = True
                        continue
                    if prune_rounds < _MAX_SCHEMA_PRUNE_ROUNDS:
                        smaller = _prune_schema(schema)
                        if smaller is not None:
                            schema = smaller
                            prune_rounds += 1
                            continue

                if isinstance(current, str):
                    markers = list(_PAGE_MARKER.finditer(current))
                    count = len(markers)
                    if count > 1:
                        pages_sent = _keep(count, limit)
                        dropped += count - pages_sent
                        current = current[: markers[pages_sent].start()].rstrip()
                    elif len(current) > 1 and limit is None:
                        # With no further page boundary, retain a prefix of the page body.
                        start = markers[0].end() if count == 1 else 0
                        if len(current[start:].strip()) <= 1:
                            raise
                        current = current[: start + (len(current) - start) * 3 // 4].rstrip()
                    else:
                        raise
                elif isinstance(current, list):
                    count = len(current)
                    if limit is None and count <= _DROP_BEFORE_SCALE_PAGES and scale_rounds < _MAX_DOWNSCALE_ROUNDS:
                        smaller_pages = [base64.b64encode(_resize(base64.b64decode(page))).decode() for page in current]
                        if smaller_pages != current:
                            current = smaller_pages
                            pages_sent = count
                            scale_rounds += 1
                            continue
                    if count <= 1:
                        raise
                    pages_sent = _keep(count, limit)
                    dropped += count - pages_sent
                    current = current[:pages_sent]
                else:
                    if temp is None:
                        temp = Path(stack.enter_context(TemporaryDirectory()))
                    if current.suffix.lower() == ".pdf":
                        from pypdf import PdfReader, PdfWriter

                        reader = PdfReader(current)
                        count = len(reader.pages)
                        if count <= 1:
                            raise
                        pages_sent = _keep(count, limit)
                        dropped += count - pages_sent
                        current = temp / f"first-{pages_sent}.pdf"
                        writer = PdfWriter()
                        writer.append(reader, pages=(0, pages_sent))
                        writer.write(current)
                    elif current.suffix.lower() in IMAGE_EXTENSIONS and scale_rounds < _MAX_DOWNSCALE_ROUNDS:
                        data = current.read_bytes()
                        resized = _resize(data)
                        if data == resized:
                            raise
                        current = temp / "resized.png"
                        current.write_bytes(resized)
                        scale_rounds += 1
                        pages_sent = 1
                    else:
                        raise

    if preflight is not None:
        result[PDF_PREFLIGHT_METADATA] = preflight
    if first_error is not None:
        result.update(
            full_input_error=first_error,
            pages_truncated=dropped,
            schema_pruned_rounds=prune_rounds,
            schema_fields_sent=len(schema.get("properties", {})),
            image_downscale_rounds=scale_rounds,
        )
        if pages_sent is not None:
            result["pages_sent"] = pages_sent
        if isinstance(current, str) and isinstance(source, str):
            result["characters_truncated"] = len(source) - len(current)
        if dropped > 0 or scale_rounds > 0 or prune_rounds > 0 or result.get("characters_truncated", 0) > 0:
            result["truncated"] = True
    return result


def render_pages(source_path: Path, dpi: int, max_pages: int | None) -> list[str]:
    """Render once so fitting a smaller request can reuse the same pages."""
    if source_path.suffix.lower() in IMAGE_EXTENSIONS:
        return [base64.b64encode(source_path.read_bytes()).decode()]
    if source_path.suffix.lower() != ".pdf":
        raise ProviderPermanentError(f"Expected a PDF or image, got {source_path.suffix}")
    from pdf2image import convert_from_path

    images = convert_from_path(str(source_path), dpi=dpi)
    if len(images) == 0:
        raise ProviderPermanentError(f"No pages found in PDF: {source_path}")
    pages = []
    for image in images[:max_pages]:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        pages.append(base64.b64encode(buf.getvalue()).decode())
    return pages


def prompt_schema(schema: _Schema, compact: bool) -> str:
    return json.dumps(schema, separators=(",", ":")) if compact else json.dumps(schema, indent=2)
