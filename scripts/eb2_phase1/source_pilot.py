"""Source the 50-document ExtractBench-2 Phase 1a pilot dataset.

Combines:
1. Real public-domain / open-license documents fetched directly from verified
   public APIs (SEC EDGAR, govinfo, FRED, IRS, Texas Instruments, arXiv,
   HuggingFace open datasets: invoices-donut, CORD-v2, FUNSD).
2. Clean, realistic Chrome-rendered HTML->PDF/image synthetic documents (with
   realistic scan/photo degradations for scanned_pdf and photo_image slots) for
   PII-heavy L2s (payslips, bank statements, clinical notes, resumes, EOBs, IDs)
   and multilingual/commercial slots where clean non-PII public samples are scarce.

Usage:
    uv run --directory ~/ExtractBench --with pymupdf --with pillow \\
        python scripts/eb2_phase1/source_pilot.py --dir ~/ExtractBench/eb2_phase1a
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import random
import shutil
import subprocess
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import fitz  # pymupdf
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

UA = {"User-Agent": "ExtractBench2Research/1.0 (research@llamaindex.ai)"}
CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def _http_get(url: str, timeout: int = 25) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _http_json(url: str, timeout: int = 25) -> Any:
    return json.loads(_http_get(url, timeout=timeout).decode("utf-8"))


def _html_to_pdf(html_str: str, out_pdf: Path) -> None:
    """Render HTML string to a PDF using headless Google Chrome."""
    with tempfile.TemporaryDirectory() as td:
        html_path = Path(td) / "doc.html"
        html_path.write_text(html_str, encoding="utf-8")
        cmd = [
            CHROME_BIN,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--print-to-pdf-no-header",
            f"--print-to-pdf={out_pdf}",
            html_path.as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _degrade_image(img: Image.Image, mode: str, seed: int) -> Image.Image:
    """Apply subtle, realistic scan or phone-photo degradation."""
    rng = random.Random(seed)
    rgb = img.convert("RGB")
    w, h = rgb.size

    if mode == "scanned_pdf":
        angle = rng.uniform(-1.1, 1.1)
        rgb = rgb.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=(244, 243, 238))
        # Slight contrast / warmth shift + gentle blur + JPEG compression artifact
        rgb = ImageEnhance.Contrast(rgb).enhance(rng.uniform(1.03, 1.12))
        rgb = ImageEnhance.Brightness(rgb).enhance(rng.uniform(0.95, 1.0))
        if rng.random() < 0.5:
            rgb = rgb.filter(ImageFilter.GaussianBlur(radius=0.35))
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=rng.randint(68, 82))
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    # photo_image: slight desk margin + gentle rotation + warm lighting + JPEG
    pad = max(24, int(min(w, h) * 0.035))
    bg_color = rng.choice([(185, 174, 158), (168, 165, 160), (205, 198, 186)])
    framed = ImageOps.expand(rgb, border=pad, fill=bg_color)
    angle = rng.uniform(-2.2, 2.2)
    framed = framed.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=bg_color)
    framed = ImageEnhance.Brightness(framed).enhance(rng.uniform(0.92, 0.99))
    framed = ImageEnhance.Contrast(framed).enhance(rng.uniform(0.96, 1.06))
    buf = io.BytesIO()
    framed.save(buf, format="JPEG", quality=rng.randint(76, 88))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _pdf_to_scanned_pdf(src_pdf: Path, out_pdf: Path, seed: int, dpi: int = 140) -> None:
    """Rasterize each page of src_pdf with scan degradation into out_pdf."""
    src = fitz.open(src_pdf)
    dst = fitz.open()
    for i, page in enumerate(src):
        pix = page.get_pixmap(dpi=dpi)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        deg = _degrade_image(img, "scanned_pdf", seed + i)
        buf = io.BytesIO()
        deg.save(buf, format="JPEG", quality=80)
        p = dst.new_page(width=page.rect.width, height=page.rect.height)
        p.insert_image(p.rect, stream=buf.getvalue())
    dst.save(out_pdf, deflate=True)
    src.close()
    dst.close()


def _pdf_first_page_to_photo(src_pdf: Path, out_jpg: Path, seed: int, dpi: int = 160) -> None:
    src = fitz.open(src_pdf)
    pix = src[0].get_pixmap(dpi=dpi)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    deg = _degrade_image(img, "photo_image", seed)
    deg.save(out_jpg, format="JPEG", quality=86)
    src.close()


def _trim_pdf(raw_bytes: bytes, out_pdf: Path, max_pages: int) -> int:
    src = fitz.open(stream=raw_bytes, filetype="pdf")
    dst = fitz.open()
    n = min(len(src), max_pages)
    dst.insert_pdf(src, from_page=0, to_page=n - 1)
    dst.save(out_pdf, deflate=True)
    src.close()
    dst.close()
    return n


def _image_bytes_to_pdf(img_bytes: bytes, out_pdf: Path) -> None:
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    w, h = img.size
    # Scale to letter-ish width (612 pt)
    scale = 612.0 / max(w, 1)
    dst = fitz.open()
    p = dst.new_page(width=w * scale, height=h * scale)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    p.insert_image(p.rect, stream=buf.getvalue())
    dst.save(out_pdf, deflate=True)
    dst.close()


# ---------------------------------------------------------------------------
# Public API fetchers
# ---------------------------------------------------------------------------

def _fetch_sec_10q_html(cik: str, out_html: Path) -> str:
    """Download latest 10-Q HTML filing for the given 10-digit CIK."""
    sub = _http_json(f"https://data.sec.gov/submissions/CIK{cik}.json")
    recent = sub["filings"]["recent"]
    for form, acc, prim in zip(recent["form"], recent["accessionNumber"], recent["primaryDocument"]):
        if form == "10-Q" and prim.endswith((".htm", ".html")):
            acc_nodash = acc.replace("-", "")
            cik_int = str(int(cik))
            url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{prim}"
            raw = _http_get(url)
            # Keep first ~450 KB (25-40 pages equivalent of financial statements + notes) cleanly
            text = raw.decode("utf-8", errors="replace")
            if len(text) > 450_000:
                cut = text.find("</table>", 420_000)
                if cut != -1:
                    text = text[: cut + 8] + "\n</body></html>"
            out_html.write_text(text, encoding="utf-8")
            return url
    raise RuntimeError(f"No 10-Q HTML found for CIK {cik}")


def _fetch_sec_exhibit10_pdf(cik: str, out_pdf: Path, max_pages: int = 8) -> str:
    """Fetch a real SEC EDGAR Exhibit 10 material contract HTML and render to PDF."""
    sub = _http_json(f"https://data.sec.gov/submissions/CIK{cik}.json")
    recent = sub["filings"]["recent"]
    cik_int = str(int(cik))
    for form, acc in zip(recent["form"], recent["accessionNumber"]):
        if form in ("10-K", "10-Q", "8-K"):
            acc_nodash = acc.replace("-", "")
            idx_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/index.json"
            try:
                idx = _http_json(idx_url)
            except Exception:
                continue
            for item in idx.get("directory", {}).get("item", []):
                name = item.get("name", "")
                if ("ex10" in name.lower() or "ex-10" in name.lower()) and name.endswith((".htm", ".html")):
                    url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{name}"
                    html_str = _http_get(url).decode("utf-8", errors="replace")
                    with tempfile.TemporaryDirectory() as td:
                        full_pdf = Path(td) / "full.pdf"
                        _html_to_pdf(html_str, full_pdf)
                        doc = fitz.open(full_pdf)
                        if len(doc) >= 6:
                            doc.close()
                            _trim_pdf(full_pdf.read_bytes(), out_pdf, max_pages=max_pages)
                            return url
                        doc.close()
    raise RuntimeError(f"No 6+p Exhibit 10 found for CIK {cik}")


def _fetch_hf_image(dataset: str, config: str, split: str, offset: int) -> tuple[bytes, str]:
    qs = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset, "length": 1})
    url = f"https://datasets-server.huggingface.co/rows?{qs}"
    data = _http_json(url)
    row = data["rows"][0]["row"]
    img_info = row.get("image") or row.get("img")
    src_url = img_info["src"]
    return _http_get(src_url), f"https://huggingface.co/datasets/{dataset} (split={split}, row={offset})"


# ---------------------------------------------------------------------------
# Clean synthetic HTML generators (completely independent of ocria/extract_data)
# ---------------------------------------------------------------------------

_THEMES: dict[str, str] = {
    # 1. Classic serif legal / formal contract (ivory paper, centered double-rule, thin hairlines, no filled bars)
    "classic_serif_legal": """
<style>
  @page { size: letter; margin: 0.72in; }
  body { font-family: Georgia, "Times New Roman", serif; color: #1c1917; background: #fffdf7; font-size: 11px; line-height: 1.55; margin: 0; }
  .header { display: block; text-align: center; border-top: 3px double #292524; border-bottom: 1px solid #292524; padding: 10px 0 8px; margin-bottom: 16px; }
  .header > div { text-align: center !important; }
  .brand { font-size: 16px; font-weight: 700; letter-spacing: 1.4px; color: #1c1917; text-transform: uppercase; }
  .title { font-size: 13px; font-style: italic; font-weight: 600; color: #44403c; margin-top: 4px; }
  .sub { color: #57534e; font-size: 9.5px; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-bottom: 14px; }
  .grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; margin-bottom: 14px; }
  .box { border-left: 2px solid #78716c; padding: 6px 10px; background: transparent; }
  .box h4 { margin: 0 0 4px; font-size: 9.5px; text-transform: uppercase; letter-spacing: 0.8px; color: #57534e; }
  table { width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 10.5px; }
  th { background: transparent; color: #1c1917; border-top: 1.5px solid #1c1917; border-bottom: 1px solid #1c1917; text-align: left; padding: 6px 6px; font-weight: 700; }
  td { border-bottom: 1px dotted #a8a29e; padding: 5px 6px; vertical-align: top; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .totals { width: 44%; margin-left: auto; margin-top: 8px; }
  .totals tr.grand td { font-weight: 700; border-top: 1.5px solid #1c1917; border-bottom: 3px double #1c1917; }
  .page-break { page-break-before: always; }
  .footer { margin-top: 18px; padding-top: 6px; border-top: 1px solid #a8a29e; font-size: 9px; color: #78716c; display: flex; justify-content: space-between; }
</style>""",

    # 2. Modern SaaS emerald/teal (rounded cards, crisp left accent bar, generous whitespace)
    "modern_saas_teal": """
<style>
  @page { size: letter; margin: 0.5in; }
  body { font-family: "Avenir Next", -apple-system, "Segoe UI", sans-serif; color: #0f172a; font-size: 10.8px; line-height: 1.48; margin: 0; }
  .header { display: flex; justify-content: space-between; align-items: center; background: #0f766e; color: #ffffff; padding: 14px 16px; border-radius: 8px; margin-bottom: 16px; }
  .brand { font-size: 17px; font-weight: 800; color: #ffffff; letter-spacing: -0.2px; }
  .title { font-size: 13px; font-weight: 700; color: #ccfbf1; text-transform: uppercase; letter-spacing: 0.8px; }
  .sub { color: #99f6e4; font-size: 9.5px; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px; }
  .grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; margin-bottom: 14px; }
  .box { border: 1px solid #e2e8f0; border-top: 3px solid #14b8a6; border-radius: 6px; padding: 9px 11px; background: #ffffff; }
  .box h4 { margin: 0 0 5px; font-size: 9.5px; text-transform: uppercase; color: #0f766e; letter-spacing: 0.5px; }
  table { width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 10.3px; }
  th { background: #f0fdfa; color: #115e59; border-bottom: 2px solid #14b8a6; text-align: left; padding: 7px 8px; font-weight: 700; }
  td { border-bottom: 1px solid #f1f5f9; padding: 6px 8px; vertical-align: top; }
  tr:nth-child(even) td { background: #f8fafc; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .totals { width: 42%; margin-left: auto; margin-top: 8px; }
  .totals tr.grand td { font-weight: 800; font-size: 12px; background: #ccfbf1; color: #134e4a; }
  .badge { display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 9.5px; font-weight: 700; background: #ffffff; color: #0f766e; }
  .page-break { page-break-before: always; }
  .footer { margin-top: 16px; padding-top: 8px; border-top: 1px solid #cbd5e1; font-size: 9px; color: #64748b; display: flex; justify-content: space-between; }
</style>""",

    # 3. Heritage crimson bank / wealth management (deep burgundy + warm gold hairline)
    "bank_heritage_crimson": """
<style>
  @page { size: letter; margin: 0.55in; }
  body { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; color: #1f2937; font-size: 10.5px; line-height: 1.42; margin: 0; }
  .header { display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 3px solid #7f1d1d; padding-bottom: 10px; margin-bottom: 14px; }
  .brand { font-family: Georgia, serif; font-size: 19px; font-weight: 700; color: #7f1d1d; letter-spacing: 0.4px; }
  .title { font-size: 14px; font-weight: 700; color: #991b1b; }
  .sub { color: #6b7280; font-size: 9.5px; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 14px; }
  .grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; margin-bottom: 14px; }
  .box { border: 1px solid #e5e7eb; border-left: 4px solid #b45309; padding: 8px 10px; background: #fffbeb; }
  .box h4 { margin: 0 0 4px; font-size: 9.5px; text-transform: uppercase; color: #7f1d1d; }
  table { width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 10px; }
  th { background: #7f1d1d; color: #fef3c7; text-align: left; padding: 6px 7px; font-weight: 600; }
  td { border-bottom: 1px solid #e5e7eb; padding: 5px 7px; vertical-align: top; }
  tr:nth-child(even) td { background: #fef2f2; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .totals { width: 42%; margin-left: auto; }
  .totals tr.grand td { font-weight: 700; background: #fee2e2; border-top: 2px solid #7f1d1d; }
  .page-break { page-break-before: always; }
  .footer { margin-top: 14px; padding-top: 6px; border-top: 1px solid #d1d5db; font-size: 9px; color: #6b7280; display: flex; justify-content: space-between; }
</style>""",

    # 4. Clinical / EMR slate blue (compact hospital lab & consultation aesthetic)
    "medical_clinical_slate": """
<style>
  @page { size: letter; margin: 0.48in; }
  body { font-family: Arial, Helvetica, sans-serif; color: #0f172a; font-size: 10.2px; line-height: 1.4; margin: 0; }
  .header { display: flex; justify-content: space-between; background: #e0f2fe; border: 1px solid #0284c7; border-left: 6px solid #0369a1; padding: 10px 12px; margin-bottom: 12px; }
  .brand { font-size: 16px; font-weight: 700; color: #0c4a6e; }
  .title { font-size: 13px; font-weight: 700; color: #0369a1; text-transform: uppercase; }
  .sub { color: #334155; font-size: 9.2px; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 10px; }
  .grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; margin-bottom: 10px; }
  .box { border: 1px solid #94a3b8; padding: 7px 9px; background: #f8fafc; }
  .box h4 { margin: 0 0 4px; font-size: 9px; text-transform: uppercase; color: #0369a1; border-bottom: 1px solid #cbd5e1; padding-bottom: 2px; }
  table { width: 100%; border-collapse: collapse; margin: 8px 0; font-size: 10px; border: 1px solid #94a3b8; }
  th { background: #0369a1; color: #fff; text-align: left; padding: 5px 7px; border: 1px solid #0284c7; }
  td { border: 1px solid #cbd5e1; padding: 4.5px 7px; vertical-align: top; }
  tr:nth-child(even) td { background: #f0f9ff; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .page-break { page-break-before: always; }
  .footer { margin-top: 12px; padding-top: 6px; border-top: 1px solid #94a3b8; font-size: 9px; color: #475569; display: flex; justify-content: space-between; }
</style>""",

    # 5. Industrial charcoal & amber (engineering spec sheet / CNC quote / facility inspection)
    "industrial_amber_tech": """
<style>
  @page { size: letter; margin: 0.5in; }
  body { font-family: "Helvetica Neue", Arial, sans-serif; color: #111827; font-size: 10.5px; line-height: 1.42; margin: 0; }
  .header { display: flex; justify-content: space-between; background: #1f2937; color: #f9fafb; padding: 12px 14px; border-bottom: 4px solid #f59e0b; margin-bottom: 14px; }
  .brand { font-size: 17px; font-weight: 800; color: #fbbf24; letter-spacing: 0.5px; }
  .title { font-size: 14px; font-weight: 700; color: #ffffff; text-transform: uppercase; }
  .sub { color: #d1d5db; font-size: 9.5px; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 12px; }
  .grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; margin-bottom: 12px; }
  .box { border: 1.5px solid #374151; padding: 8px 10px; background: #f9fafb; }
  .box h4 { margin: 0 0 4px; font-size: 9.5px; text-transform: uppercase; color: #b45309; font-weight: 800; }
  table { width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 10px; }
  th { background: #374151; color: #fef3c7; text-align: left; padding: 6px 7px; border-bottom: 2px solid #f59e0b; }
  td { border-bottom: 1px solid #d1d5db; padding: 5px 7px; vertical-align: top; }
  tr:nth-child(even) td { background: #fffbeb; }
  .num { text-align: right; font-family: ui-monospace, Menlo, monospace; }
  .totals { width: 42%; margin-left: auto; }
  .totals tr.grand td { font-weight: 800; background: #fef3c7; border-top: 2px solid #1f2937; }
  .page-break { page-break-before: always; }
  .footer { margin-top: 14px; padding-top: 6px; border-top: 2px solid #374151; font-size: 9px; color: #4b5563; display: flex; justify-content: space-between; }
</style>""",

    # 6. Logistics / freight carbon-copy monospace form (heavy black boxes, Courier/Mono, zero colors)
    "logistics_carbon_mono": """
<style>
  @page { size: letter; margin: 0.45in; }
  body { font-family: "Courier New", Courier, ui-monospace, monospace; color: #111111; font-size: 10px; line-height: 1.38; margin: 0; }
  .header { display: flex; justify-content: space-between; border: 2px solid #000; padding: 8px 10px; margin-bottom: 10px; background: #fff; }
  .brand { font-size: 14px; font-weight: 700; text-transform: uppercase; }
  .title { font-size: 13px; font-weight: 700; text-transform: uppercase; border: 1.5px solid #000; padding: 2px 6px; display: inline-block; }
  .sub { font-size: 9px; color: #333; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 0; margin-bottom: 10px; border: 1.5px solid #000; }
  .grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 0; margin-bottom: 10px; border: 1.5px solid #000; }
  .box { border-right: 1px solid #000; padding: 6px 8px; background: #fff; }
  .box:last-child { border-right: none; }
  .box h4 { margin: 0 0 4px; font-size: 9px; text-transform: uppercase; border-bottom: 1px solid #000; padding-bottom: 2px; }
  table { width: 100%; border-collapse: collapse; margin: 8px 0; border: 1.5px solid #000; font-size: 9.8px; }
  th { background: #e5e5e5; color: #000; border: 1px solid #000; text-align: left; padding: 5px 6px; text-transform: uppercase; }
  td { border: 1px solid #000; padding: 4.5px 6px; vertical-align: top; }
  .num { text-align: right; }
  .totals { width: 46%; margin-left: auto; }
  .totals tr.grand td { font-weight: 700; background: #e5e5e5; }
  .page-break { page-break-before: always; }
  .footer { margin-top: 12px; padding-top: 6px; border-top: 1.5px dashed #000; font-size: 9px; display: flex; justify-content: space-between; }
</style>""",

    # 7. Japanese official boxed-grid document (Hiragino/Yu Gothic, 4-sided borders, crimson seal accent)
    "japanese_grid_official": """
<style>
  @page { size: A4; margin: 0.55in; }
  body { font-family: "Hiragino Kaku Gothic ProN", "Yu Gothic", "Meiryo", sans-serif; color: #111827; font-size: 10.5px; line-height: 1.55; margin: 0; }
  .header { display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 2px solid #111827; padding-bottom: 8px; margin-bottom: 14px; }
  .brand { font-size: 16px; font-weight: 700; color: #111827; }
  .title { font-size: 15px; font-weight: 700; color: #991b1b; border: 1.5px solid #991b1b; padding: 2px 10px; display: inline-block; }
  .sub { color: #4b5563; font-size: 9.5px; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 12px; }
  .box { border: 1px solid #374151; padding: 8px 10px; background: #ffffff; }
  .box h4 { margin: 0 0 4px; font-size: 9.5px; color: #111827; background: #f3f4f6; padding: 2px 6px; }
  table { width: 100%; border-collapse: collapse; margin: 10px 0; border: 1.5px solid #111827; font-size: 10px; }
  th { background: #f3f4f6; color: #111827; border: 1px solid #374151; text-align: left; padding: 6px 7px; font-weight: 700; }
  td { border: 1px solid #6b7280; padding: 5px 7px; vertical-align: top; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .page-break { page-break-before: always; }
  .footer { margin-top: 14px; padding-top: 6px; border-top: 1px solid #9ca3af; font-size: 9px; color: #4b5563; display: flex; justify-content: space-between; }
</style>""",

    # 8. Swiss / European minimalist black-and-white grotesk (ultra-clean hairlines, bold black type)
    "euro_minimal_bw": """
<style>
  @page { size: A4; margin: 0.6in; }
  body { font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; color: #000000; font-size: 10.5px; line-height: 1.48; margin: 0; }
  .header { display: flex; justify-content: space-between; align-items: flex-start; border-top: 5px solid #000; padding-top: 12px; margin-bottom: 18px; }
  .brand { font-size: 18px; font-weight: 800; letter-spacing: -0.5px; color: #000; }
  .title { font-size: 20px; font-weight: 300; letter-spacing: 1px; color: #000; text-transform: uppercase; }
  .sub { color: #525252; font-size: 9.5px; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 16px; }
  .grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 14px; margin-bottom: 16px; }
  .box { border-top: 1px solid #000; padding: 6px 0; background: transparent; }
  .box h4 { margin: 0 0 5px; font-size: 9px; text-transform: uppercase; letter-spacing: 1px; color: #525252; }
  table { width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 10.2px; }
  th { background: transparent; color: #000; border-bottom: 2px solid #000; text-align: left; padding: 6px 4px; font-weight: 700; text-transform: uppercase; font-size: 9px; letter-spacing: 0.6px; }
  td { border-bottom: 1px solid #d4d4d4; padding: 6px 4px; vertical-align: top; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .totals { width: 40%; margin-left: auto; }
  .totals tr.grand td { font-weight: 800; font-size: 12px; border-top: 2px solid #000; border-bottom: 2px solid #000; }
  .page-break { page-break-before: always; }
  .footer { margin-top: 18px; padding-top: 6px; border-top: 1px solid #000; font-size: 9px; color: #525252; display: flex; justify-content: space-between; }
</style>""",

    # 9. Municipal / utility forest green (civic letterhead, sage tinted boxes)
    "municipal_gov_green": """
<style>
  @page { size: letter; margin: 0.55in; }
  body { font-family: "Trebuchet MS", "Segoe UI", Arial, sans-serif; color: #14532d; font-size: 10.8px; line-height: 1.44; margin: 0; }
  .header { display: flex; justify-content: space-between; border-bottom: 3px solid #166534; padding-bottom: 10px; margin-bottom: 14px; }
  .brand { font-size: 17px; font-weight: 700; color: #166534; }
  .title { font-size: 14px; font-weight: 700; color: #15803d; text-transform: uppercase; }
  .sub { color: #3f6212; font-size: 9.5px; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 14px; }
  .box { border: 1px solid #86efac; border-radius: 5px; padding: 8px 10px; background: #f0fdf4; color: #1f2937; }
  .box h4 { margin: 0 0 4px; font-size: 9.5px; text-transform: uppercase; color: #166534; }
  table { width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 10.3px; color: #1f2937; }
  th { background: #166534; color: #fff; text-align: left; padding: 6px 8px; }
  td { border-bottom: 1px solid #dcfce7; padding: 5px 8px; vertical-align: top; }
  tr:nth-child(even) td { background: #f7fee7; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .totals { width: 42%; margin-left: auto; }
  .totals tr.grand td { font-weight: 700; background: #dcfce7; border-top: 2px solid #166534; }
  .page-break { page-break-before: always; }
  .footer { margin-top: 14px; padding-top: 6px; border-top: 1px solid #86efac; font-size: 9px; color: #4d7c0f; display: flex; justify-content: space-between; }
</style>""",

    # 10. University / academic maroon & ivory parchment (classic registrar/exam typography)
    "academic_maroon_serif": """
<style>
  @page { size: letter; margin: 0.6in; }
  body { font-family: "Palatino Linotype", Palatino, Georgia, serif; color: #1f2937; font-size: 11px; line-height: 1.5; margin: 0; }
  .header { display: flex; justify-content: space-between; align-items: center; background: #fdf2f8; border-top: 4px solid #831843; border-bottom: 1px solid #831843; padding: 10px 14px; margin-bottom: 14px; }
  .brand { font-size: 16px; font-weight: 700; color: #831843; letter-spacing: 0.5px; }
  .title { font-size: 13.5px; font-weight: 700; color: #9d174d; }
  .sub { color: #6b7280; font-size: 9.5px; font-family: Arial, sans-serif; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px; }
  .box { border: 1px solid #fbcfe8; padding: 8px 10px; background: #fff; }
  .box h4 { margin: 0 0 4px; font-size: 9.5px; text-transform: uppercase; color: #831843; font-family: Arial, sans-serif; }
  table { width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 10.3px; font-family: Arial, sans-serif; }
  th { background: #831843; color: #fff; text-align: left; padding: 6px 8px; }
  td { border-bottom: 1px solid #e5e7eb; padding: 5px 8px; vertical-align: top; }
  tr:nth-child(even) td { background: #fdf2f8; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .page-break { page-break-before: always; }
  .footer { margin-top: 14px; padding-top: 6px; border-top: 1px solid #f9a8d4; font-size: 9px; color: #6b7280; display: flex; justify-content: space-between; }
</style>""",

    # 11. Commercial catalog bold violet/indigo (retail/distributor price list look)
    "catalog_bold_indigo": """
<style>
  @page { size: letter; margin: 0.45in; }
  body { font-family: "Helvetica Neue", Arial, sans-serif; color: #1e1b4b; font-size: 10.5px; line-height: 1.4; margin: 0; }
  .header { display: flex; justify-content: space-between; align-items: center; background: linear-gradient(90deg, #312e81 0%, #4f46e5 100%); color: #fff; padding: 12px 16px; margin-bottom: 12px; }
  .brand { font-size: 17px; font-weight: 800; color: #ffffff; }
  .title { font-size: 13px; font-weight: 700; color: #e0e7ff; text-transform: uppercase; }
  .sub { color: #c7d2fe; font-size: 9.5px; }
  table { width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 10px; }
  th { background: #eef2ff; color: #312e81; border-top: 2px solid #4f46e5; border-bottom: 2px solid #4f46e5; text-align: left; padding: 6px 8px; font-weight: 700; }
  td { border-bottom: 1px solid #e0e7ff; padding: 5px 8px; vertical-align: top; }
  tr:nth-child(even) td { background: #f5f3ff; }
  .num { text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }
  .page-break { page-break-before: always; }
  .footer { margin-top: 12px; font-size: 9px; color: #6366f1; display: flex; justify-content: space-between; }
</style>""",

    # 12. Payroll / insurance voucher (dashed perforation, compact olive/slate micro-headers)
    "payroll_voucher_olive": """
<style>
  @page { size: letter; margin: 0.48in; }
  body { font-family: Verdana, Geneva, sans-serif; color: #1c1917; font-size: 9.8px; line-height: 1.4; margin: 0; }
  .header { display: flex; justify-content: space-between; border-bottom: 2px dashed #57534e; padding-bottom: 9px; margin-bottom: 12px; }
  .brand { font-size: 15px; font-weight: 700; color: #365314; }
  .title { font-size: 12.5px; font-weight: 700; color: #1c1917; background: #ecfccb; border: 1px solid #84cc16; padding: 3px 8px; display: inline-block; }
  .sub { color: #57534e; font-size: 9px; }
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 10px; }
  .grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; margin-bottom: 10px; }
  .box { border: 1px solid #a8a29e; padding: 7px 9px; background: #fafaf9; }
  .box h4 { margin: 0 0 4px; font-size: 8.8px; text-transform: uppercase; color: #365314; }
  table { width: 100%; border-collapse: collapse; margin: 8px 0; font-size: 9.5px; }
  th { background: #3f6212; color: #fff; text-align: left; padding: 5px 6px; }
  td { border-bottom: 1px solid #d6d3d1; padding: 4.5px 6px; vertical-align: top; }
  tr:nth-child(even) td { background: #f7fee7; }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .page-break { page-break-before: always; }
  .footer { margin-top: 12px; padding-top: 6px; border-top: 1px dashed #78716c; font-size: 8.8px; color: #57534e; display: flex; justify-content: space-between; }
</style>""",
}

_DOC_THEME_MAP: dict[str, str] = {
    "eb2_transactional_payroll_payslip_001": "payroll_voucher_olive",
    "eb2_statements_bank_credit_card_001": "bank_heritage_crimson",
    "eb2_statements_bank_credit_card_002": "euro_minimal_bw",
    "eb2_statements_bank_credit_card_003": "modern_saas_teal",
    "eb2_healthcare_clinical_note_001": "medical_clinical_slate",
    "eb2_hr_resume_cv_001": "modern_saas_teal",
    "eb2_hr_resume_cv_002": "euro_minimal_bw",
    "eb2_insurance_claim_eob_001": "medical_clinical_slate",
    "eb2_identity_personal_id_reg_001": "japanese_grid_official",
    "eb2_transactional_invoice_003": "euro_minimal_bw",
    "eb2_transactional_shipping_logistics_001": "logistics_carbon_mono",
    "eb2_transactional_shipping_logistics_002": "logistics_carbon_mono",
    "eb2_transactional_shipping_logistics_003": "industrial_amber_tech",
    "eb2_transactional_po_quote_001": "municipal_gov_green",
    "eb2_transactional_po_quote_002": "industrial_amber_tech",
    "eb2_transactional_utility_bill_001": "municipal_gov_green",
    "eb2_education_exam_coursework_001": "japanese_grid_official",
    "eb2_education_exam_coursework_002": "academic_maroon_serif",
    "eb2_education_exam_coursework_003": "classic_serif_legal",
    "eb2_education_academic_record_001": "academic_maroon_serif",
    "eb2_education_academic_record_002": "modern_saas_teal",
    "eb2_legal_contract_001": "classic_serif_legal",
    "eb2_legal_court_litigation_001": "japanese_grid_official",
    "eb2_technical_datasheet_spec_001": "industrial_amber_tech",
    "eb2_technical_inspection_maintenance_001": "industrial_amber_tech",
    "eb2_healthcare_lab_diagnostic_001": "medical_clinical_slate",
    "eb2_healthcare_lab_diagnostic_002": "municipal_gov_green",
    "eb2_catalogs_price_list_brochure_001": "catalog_bold_indigo",
    "eb2_catalogs_price_list_brochure_002": "modern_saas_teal",
    "eb2_catalogs_price_list_brochure_003": "japanese_grid_official",
    "eb2_statements_investment_fund_001": "bank_heritage_crimson",
    "eb2_insurance_policy_quote_001": "payroll_voucher_olive",
    "eb2_real_estate_deed_lease_listing_001": "classic_serif_legal",
    "eb2_mixed_packets_multi_doc_bundle_001": "euro_minimal_bw",
}

_ACTIVE_THEME = "modern_saas_teal"


def _wrap_html(title: str, body: str, extra_css: str = "") -> str:
    css = _THEMES.get(_ACTIVE_THEME, _THEMES["modern_saas_teal"])
    return f"<!doctype html><html><head><meta charset=utf-8><title>{title}</title>{css}{extra_css}</head><body>{body}</body></html>"


def _synth_html(doc_id: str) -> str:
    """Return bespoke, realistic HTML for each clean synthetic slot."""
    global _ACTIVE_THEME
    _ACTIVE_THEME = _DOC_THEME_MAP.get(doc_id, "modern_saas_teal")

    if doc_id == "eb2_transactional_payroll_payslip_001":
        return _wrap_html("Pay Stub", """
        <div class="header">
          <div><div class="brand">NORTHSTAR PRECISION MANUFACTURING LLC</div><div class="sub">4120 Industrial Pkwy, Suite 200, Columbus, OH 43228 | EIN: 47-8821904</div></div>
          <div style="text-align:right"><div class="title">Earnings Statement</div><div class="sub">Pay Period: 09/01/2025 – 09/14/2025<br>Pay Date: 09/19/2025 | Check #48219</div></div>
        </div>
        <div class="grid2">
          <div class="box"><h4>Employee Information</h4><b>Jordan M. Alvarez</b><br>Employee ID: EMP-004192<br>Dept: Quality Engineering (QE-04)<br>Filing Status: Single / 0 Allowances</div>
          <div class="box"><h4>Direct Deposit Distribution</h4>Checking ****7412 (First Heartland Bank): <b>$2,618.42</b><br>Savings ****1109 (First Heartland Bank): <b>$350.00</b><br>Total Net Pay Deposited: <b>$2,968.42</b></div>
        </div>
        <table>
          <thead><tr><th>Earnings</th><th class="num">Rate</th><th class="num">Hours</th><th class="num">Current</th><th class="num">YTD</th></tr></thead>
          <tbody>
            <tr><td>Regular Salary</td><td class="num">52.50</td><td class="num">80.00</td><td class="num">4,200.00</td><td class="num">79,800.00</td></tr>
            <tr><td>Shift Differential (2nd)</td><td class="num">4.00</td><td class="num">12.00</td><td class="num">48.00</td><td class="num">624.00</td></tr>
            <tr><td>Spot Performance Bonus</td><td class="num">—</td><td class="num">—</td><td class="num">250.00</td><td class="num">1,250.00</td></tr>
            <tr><td><b>Gross Pay</b></td><td></td><td class="num"><b>92.00</b></td><td class="num"><b>4,498.00</b></td><td class="num"><b>81,674.00</b></td></tr>
          </tbody>
        </table>
        <div class="grid2">
          <table>
            <thead><tr><th>Taxes</th><th class="num">Current</th><th class="num">YTD</th></tr></thead>
            <tbody>
              <tr><td>Federal Income Tax</td><td class="num">692.40</td><td class="num">12,488.20</td></tr>
              <tr><td>Social Security (OASDI)</td><td class="num">278.88</td><td class="num">5,063.79</td></tr>
              <tr><td>Medicare</td><td class="num">65.22</td><td class="num">1,184.27</td></tr>
              <tr><td>Ohio State Income Tax</td><td class="num">141.18</td><td class="num">2,564.10</td></tr>
            </tbody>
          </table>
          <table>
            <thead><tr><th>Pre-Tax / Post-Tax Deductions</th><th class="num">Current</th><th class="num">YTD</th></tr></thead>
            <tbody>
              <tr><td>401(k) Traditional (6%)</td><td class="num">269.88</td><td class="num">4,900.44</td></tr>
              <tr><td>Medical PPO (Pre-Tax)</td><td class="num">68.50</td><td class="num">1,301.50</td></tr>
              <tr><td>Dental &amp; Vision</td><td class="num">13.52</td><td class="num">256.88</td></tr>
              <tr><td><b>Total Deductions &amp; Taxes</b></td><td class="num"><b>1,529.58</b></td><td class="num"><b>27,759.18</b></td></tr>
            </tbody>
          </table>
        </div>
        <div class="box"><h4>PTO Balances</h4>Vacation Accrued: 68.50 hrs | Sick Leave: 32.00 hrs | Floating Holiday: 8.00 hrs</div>
        """)

    if doc_id == "eb2_statements_bank_credit_card_001":
        return _wrap_html("Bank Statement", """
        <div class="header">
          <div><div class="brand">CASCADE VALLEY BANK</div><div class="sub">Member FDIC | P.O. Box 14920, Portland, OR 97293 | 1-800-555-0194</div></div>
          <div style="text-align:right"><div class="title">Business Checking Statement</div><div class="sub">Statement Period: Aug 01, 2025 – Aug 31, 2025<br>Account Number: ****-****-6841</div></div>
        </div>
        <div class="grid2">
          <div class="box"><h4>Account Holder</h4><b>Willamette Roasters Supply Co.</b><br>814 SE Stark St, Unit B<br>Portland, OR 97214</div>
          <div class="box"><h4>Account Summary</h4>Beginning Balance (08/01/2025): <b>$18,420.55</b><br>Deposits &amp; Credits (3): <b>+$14,890.00</b><br>Withdrawals &amp; Debits (6): <b>-$9,342.18</b><br>Ending Balance (08/31/2025): <b>$23,968.37</b></div>
        </div>
        <table>
          <thead><tr><th>Date</th><th>Description</th><th>Ref / Check</th><th class="num">Debit</th><th class="num">Credit</th><th class="num">Balance</th></tr></thead>
          <tbody>
            <tr><td>08/03</td><td>ACH Deposit – Square Merchant Settlement</td><td>ACH-99214</td><td class="num"></td><td class="num">6,420.00</td><td class="num">24,840.55</td></tr>
            <tr><td>08/05</td><td>Check Paid – Pacific Green Coffee Importers</td><td>CHK 1048</td><td class="num">4,180.00</td><td class="num"></td><td class="num">20,660.55</td></tr>
            <tr><td>08/08</td><td>ACH Debit – Cascade Commercial Property Rent</td><td>ACH-31102</td><td class="num">2,650.00</td><td class="num"></td><td class="num">18,010.55</td></tr>
            <tr><td>08/12</td><td>Wire Credit – Alder Creek Cafe Wholesale</td><td>WIR-44810</td><td class="num"></td><td class="num">5,230.00</td><td class="num">23,240.55</td></tr>
            <tr><td>08/15</td><td>POS Debit – Uline Packaging Supplies</td><td>CRD-8821</td><td class="num">612.45</td><td class="num"></td><td class="num">22,628.10</td></tr>
            <tr><td>08/19</td><td>ACH Debit – Portland General Electric</td><td>ACH-55190</td><td class="num">384.73</td><td class="num"></td><td class="num">22,243.37</td></tr>
            <tr><td>08/22</td><td>ACH Deposit – Stripe Wholesale Payout</td><td>ACH-99871</td><td class="num"></td><td class="num">3,240.00</td><td class="num">25,483.37</td></tr>
            <tr><td>08/26</td><td>ACH Debit – Gusto Payroll Tax Remittance</td><td>ACH-77412</td><td class="num">1,490.00</td><td class="num"></td><td class="num">23,993.37</td></tr>
            <tr><td>08/31</td><td>Monthly Business Maintenance Fee</td><td>FEE-0825</td><td class="num">25.00</td><td class="num"></td><td class="num">23,968.37</td></tr>
          </tbody>
        </table>
        <div class="footer"><span>Page 1 of 1</span><span>Please report discrepancies within 30 days.</span></div>
        """)

    if doc_id == "eb2_statements_bank_credit_card_002":
        return _wrap_html("Estado de Cuenta", """
        <div class="header">
          <div><div class="brand">BANCO ATLÁNTICO DEL SUR S.A.</div><div class="sub">Av. Paseo de la Reforma 505, Cuauhtémoc, 06500 Ciudad de México | RFC: BAS940218KL3</div></div>
          <div style="text-align:right"><div class="title">Estado de Cuenta Mensual</div><div class="sub">Periodo: 01/10/2025 al 31/10/2025<br>Cuenta CLABE: 012180004918273645 | Moneda: MXN</div></div>
        </div>
        <div class="grid2">
          <div class="box"><h4>Titular de la Cuenta</h4><b>Sofía Elena Mendoza Vargas</b><br>Calle Durango 214, Col. Roma Norte<br>CP 06700, Ciudad de México</div>
          <div class="box"><h4>Resumen del Periodo (MXN)</h4>Saldo Inicial: <b>$42,150.00</b><br>Abonos / Depósitos: <b>+$28,500.00</b><br>Cargos / Retiros: <b>-$17,845.60</b><br>Saldo Final al 31/10/2025: <b>$52,804.40</b></div>
        </div>
        <table>
          <thead><tr><th>Fecha</th><th>Concepto / Referencia</th><th class="num">Cargos</th><th class="num">Abonos</th><th class="num">Saldo</th></tr></thead>
          <tbody>
            <tr><td>02/10/2025</td><td>SPEI Recibido – Nómina Soluciones Digitales MX</td><td class="num"></td><td class="num">28,500.00</td><td class="num">70,650.00</td></tr>
            <tr><td>04/10/2025</td><td>Pago Domiciliado – CFE Suministrador de Servicios</td><td class="num">1,240.50</td><td class="num"></td><td class="num">69,409.50</td></tr>
            <tr><td>09/10/2025</td><td>Compra TDD – Supermercado La Comer Roma</td><td class="num">2,385.10</td><td class="num"></td><td class="num">67,024.40</td></tr>
            <tr><td>14/10/2025</td><td>SPEI Enviado – Renta Depto 4B Octubre</td><td class="num">12,500.00</td><td class="num"></td><td class="num">54,524.40</td></tr>
            <tr><td>21/10/2025</td><td>Compra TDD – Farmacias del Ahorro</td><td class="num">620.00</td><td class="num"></td><td class="num">53,904.40</td></tr>
            <tr><td>28/10/2025</td><td>Cargo Servicio – Telmex Infinitum Residencial</td><td class="num">599.00</td><td class="num"></td><td class="num">53,305.40</td></tr>
            <tr><td>30/10/2025</td><td>Comisión Anualidad Tarjeta + IVA</td><td class="num">501.00</td><td class="num"></td><td class="num">52,804.40</td></tr>
          </tbody>
        </table>
        <div class="footer"><span>GAT Nominal: 0.00% | CAT Informativo: N/A</span><span>Página 1 de 1</span></div>
        """)

    if doc_id == "eb2_statements_bank_credit_card_003":
        return _wrap_html("Corporate Credit Card Statement", """
        <div class="header">
          <div><div class="brand">MERIDIAN COMMERCIAL CARD</div><div class="sub">Corporate Visa Signature | P.O. Box 90210, Wilmington, DE 19850</div></div>
          <div style="text-align:right"><div class="title">Monthly Card Statement</div><div class="sub">Closing Date: 10/24/2025 | Payment Due: 11/18/2025<br>Card Ending In: 9042</div></div>
        </div>
        <div class="grid3">
          <div class="box"><h4>Cardholder</h4><b>Priya Nair</b><br>Clearline BioSystems Inc.<br>Cost Center: R&amp;D-204</div>
          <div class="box"><h4>Balance Summary</h4>Previous Balance: $1,840.22<br>Payments/Credits: -$1,840.22<br>New Purchases: $2,419.85<br><b>New Balance: $2,419.85</b></div>
          <div class="box"><h4>Credit &amp; Payment</h4>Credit Limit: $15,000.00<br>Available Credit: $12,580.15<br>Minimum Due: $75.00<br>Purchase APR: 19.99% (v)</div>
        </div>
        <table>
          <thead><tr><th>Trans Date</th><th>Post Date</th><th>Merchant Name &amp; Location</th><th>Category</th><th class="num">Amount (USD)</th></tr></thead>
          <tbody>
            <tr><td>09/28/2025</td><td>09/29/2025</td><td>DELTA AIR LINES 0062391847 ATLANTA GA</td><td>Travel – Air</td><td class="num">648.40</td></tr>
            <tr><td>10/02/2025</td><td>10/03/2025</td><td>MARRIOTT COURTYARD BOSTON MA</td><td>Lodging</td><td class="num">892.15</td></tr>
            <tr><td>10/04/2025</td><td>10/05/2025</td><td>UBER *TRIP HELP.UBER.COM CA</td><td>Ground Transport</td><td class="num">64.80</td></tr>
            <tr><td>10/09/2025</td><td>10/10/2025</td><td>AMAZON WEB SERVICES AWS.AMAZON.COM WA</td><td>Cloud Services</td><td class="num">412.50</td></tr>
            <tr><td>10/15/2025</td><td>10/16/2025</td><td>FISHER SCIENTIFIC PITTSBURGH PA</td><td>Lab Supplies</td><td class="num">318.00</td></tr>
            <tr><td>10/20/2025</td><td>10/21/2025</td><td>SWEETGREEN TEAM LUNCH CAMBRIDGE MA</td><td>Meals</td><td class="num">84.00</td></tr>
          </tbody>
        </table>
        <div class="footer"><span>Rewards Points Earned This Cycle: 4,840 pts</span><span>Page 1 of 1</span></div>
        """)

    if doc_id == "eb2_healthcare_clinical_note_001":
        return _wrap_html("Compte-rendu de consultation", """
        <div class="header">
          <div><div class="brand">CENTRE MÉDICAL SAINT-LAURENT</div><div class="sub">18 Rue de la République, 69002 Lyon, France | Tél: +33 4 72 00 18 42 | FINESS: 690784122</div></div>
          <div style="text-align:right"><div class="title">Compte-Rendu de Consultation</div><div class="sub">Date: 14/10/2025 | Service: Cardiologie<br>Médecin: Dr Claire Beaumont (RPPS 10004928173)</div></div>
        </div>
        <div class="grid2">
          <div class="box"><h4>Patient (Fictif)</h4><b>M. Luc Moreau</b><br>Né le: 12/05/1968 (57 ans)<br>IPP: LY-2025-084912</div>
          <div class="box"><h4>Constantes Vitales</h4>TA: 138/84 mmHg | FC: 72 bpm<br>SpO2: 98% AA | Poids: 81 kg | Taille: 178 cm<br>IMC: 25.6 kg/m² | Température: 36.7 °C</div>
        </div>
        <div class="box" style="margin-bottom:10px"><h4>Motif &amp; Antécédents</h4>Suivi annuel d'une hypertension artérielle essentielle bien équilibrée. Pas de douleur thoracique ni de dyspnée d'effort. Antécédent de dyslipidémie modérée. Non-fumeur depuis 2019. Allergies connues: Pénicilline (urticaire).</div>
        <table>
          <thead><tr><th>Examen / Paramètre</th><th>Résultat</th><th>Interprétation</th></tr></thead>
          <tbody>
            <tr><td>ECG 12 dérivations</td><td>Rythme sinusal régulier à 72/min, PR 160 ms, QRS 88 ms</td><td>Normal, sans trouble de repolarisation</td></tr>
            <tr><td>Échocardiographie transthoracique</td><td>FEVG 62%, pas d'hypertrophie VG significative</td><td>Fonction systolique conservée</td></tr>
            <tr><td>Bilan lipidique (08/10/2025)</td><td>LDL-c: 1.12 g/L | HDL-c: 0.54 g/L | Triglycérides: 1.28 g/L</td><td>Objectif atteint sous statine</td></tr>
          </tbody>
        </table>
        <div class="box"><h4>Traitement Prescrit &amp; Plan de Suivi</h4>
          1. Amlodipine 5 mg — 1 comprimé le matin (renouvellement 6 mois).<br>
          2. Atorvastatine 20 mg — 1 comprimé le soir.<br>
          <b>Prochain rendez-vous:</b> Contrôle cardiologique dans 12 mois avec bilan biologique (ionogramme, créatininémie, bilan lipidique).
        </div>
        """)

    if doc_id == "eb2_hr_resume_cv_001":
        return _wrap_html("Resume", """
        <div class="header">
          <div><div class="brand">MARCUS T. HENDERSON</div><div class="sub">Seattle, WA | marcus.henderson@example.org | github.com/mhenderson-dev | (206) 555-0148</div></div>
          <div style="text-align:right"><span class="badge">Staff Data Platform Engineer</span></div>
        </div>
        <div class="box" style="margin-bottom:12px"><h4>Summary</h4>Distributed systems and data platform engineer with 9+ years designing petabyte-scale lakehouse pipelines, streaming ingestion architectures, and ML feature stores in Python, Rust, and SQL.</div>
        <h3 style="margin:8px 0 4px;color:#1e3a5f">Experience</h3>
        <table>
          <thead><tr><th>Role &amp; Organization</th><th>Location</th><th>Dates</th></tr></thead>
          <tbody>
            <tr><td><b>Staff Data Platform Engineer</b> — Rainier Cloud Analytics<br><span class="sub">Led 7-engineer team migrating 400TB/day Kafka→Iceberg ingestion; reduced p99 query latency by 61% and cloud spend by $1.4M/yr.</span></td><td>Seattle, WA</td><td>Mar 2022 – Present</td></tr>
            <tr><td><b>Senior Software Engineer</b> — Northwind Logistics Tech<br><span class="sub">Built real-time shipment ETA prediction service (Rust + gRPC, 18k RPS); authored schema registry used by 120+ microservices.</span></td><td>Bellevue, WA</td><td>Jul 2019 – Feb 2022</td></tr>
            <tr><td><b>Data Engineer</b> — Sound Health Informatics<br><span class="sub">Engineered HIPAA-compliant ETL workflows in Spark and Airflow across 14 hospital EHR feeds.</span></td><td>Seattle, WA</td><td>Jun 2016 – Jun 2019</td></tr>
          </tbody>
        </table>
        <div class="grid2">
          <div class="box"><h4>Education</h4><b>B.S. in Computer Science</b><br>University of Washington, Seattle (2012 – 2016)<br>GPA: 3.84 / 4.00</div>
          <div class="box"><h4>Core Technical Skills</h4>Languages: Python, Rust, SQL, Go, Scala<br>Systems: Apache Iceberg, Kafka, Spark, Trino, Kubernetes, Terraform, PostgreSQL</div>
        </div>
        """)

    if doc_id == "eb2_hr_resume_cv_002":
        return _wrap_html("Lebenslauf", """
        <div class="header">
          <div><div class="brand">DR. HANNAH K. WEBER</div><div class="sub">München, Deutschland | hannah.weber@beispiel.de | +49 89 5550 1824</div></div>
          <div style="text-align:right"><div class="title">Lebenslauf</div><div class="sub">Leiterin Robotik &amp; Industrielle Bildverarbeitung</div></div>
        </div>
        <h3 style="margin:8px 0 4px;color:#1e3a5f">Berufserfahrung</h3>
        <table>
          <thead><tr><th>Zeitraum</th><th>Position &amp; Unternehmen</th><th>Schwerpunkte</th></tr></thead>
          <tbody>
            <tr><td>04/2021 – heute</td><td><b>Teamleiterin Computer Vision</b><br>Isar Automatisierung GmbH, München</td><td>Aufbau eines 12-köpfigen Teams für 3D-Qualitätsprüfung; Einführung von PyTorch/TensorRT auf Edge-Systemen (-38% Ausschussrate).</td></tr>
            <tr><td>09/2018 – 03/2021</td><td><b>Senior Algorithm Engineer</b><br>Bavaria Sensorik AG, Augsburg</td><td>Entwicklung kalibrierter Stereo-Kamerasysteme in C++17 und CUDA für Hochgeschwindigkeits-Fertigungslinien.</td></tr>
            <tr><td>10/2014 – 08/2018</td><td><b>Wissenschaftliche Mitarbeiterin</b><br>Technische Universität München (TUM)</td><td>Promotion (Dr.-Ing., summa cum laude) über robuste Objekterkennung unter industriellen Lichtbedingungen.</td></tr>
          </tbody>
        </table>
        <div class="grid2">
          <div class="box"><h4>Ausbildung</h4><b>Dr.-Ing. Elektrotechnik und Informationstechnik</b>, TU München (2018)<br><b>M.Sc. Robotik &amp; Kognition</b>, RWTH Aachen (2014)</div>
          <div class="box"><h4>Sprachen &amp; Kompetenzen</h4>Deutsch (Muttersprache), Englisch (C2), Französisch (B1)<br>C++, Python, CUDA, OpenCV, ROS 2, PyTorch, ISO 13849</div>
        </div>
        """)

    if doc_id == "eb2_insurance_claim_eob_001":
        return _wrap_html("Explanation of Benefits", """
        <div class="header">
          <div><div class="brand">BLUECREST HEALTH PLAN</div><div class="sub">THIS IS NOT A BILL | Member Services: 1-888-555-0172 | P.O. Box 7400, Denver, CO 80201</div></div>
          <div style="text-align:right"><div class="title">Explanation of Benefits</div><div class="sub">Statement Date: 10/15/2025<br>Claim Number: CLM-2025-8841209</div></div>
        </div>
        <div class="grid2">
          <div class="box"><h4>Member Details</h4><b>Daniel R. Cho</b><br>Member ID: BCH-99204182<br>Group Number: GRP-44109 (Summit Tech PPO)</div>
          <div class="box"><h4>Provider &amp; Deductible Status</h4>Provider: Front Range Orthopedic Clinic (In-Network)<br>Service Date: 09/29/2025<br>Annual Deductible Met: $1,250.00 / $1,500.00</div>
        </div>
        <table>
          <thead><tr><th>CPT Code</th><th>Service Description</th><th class="num">Billed</th><th class="num">Allowed</th><th class="num">Plan Paid</th><th class="num">Deductible</th><th class="num">Coinsurance</th><th class="num">You Owe</th></tr></thead>
          <tbody>
            <tr><td>99214</td><td>Office/Outpatient Visit – Est. Patient</td><td class="num">285.00</td><td class="num">192.00</td><td class="num">153.60</td><td class="num">0.00</td><td class="num">38.40</td><td class="num">38.40</td></tr>
            <tr><td>73721</td><td>MRI Lower Extremity Joint w/o Contrast</td><td class="num">1,640.00</td><td class="num">820.00</td><td class="num">456.00</td><td class="num">250.00</td><td class="num">114.00</td><td class="num">364.00</td></tr>
            <tr><td>97110</td><td>Therapeutic Exercises (2 units)</td><td class="num">190.00</td><td class="num">118.00</td><td class="num">94.40</td><td class="num">0.00</td><td class="num">23.60</td><td class="num">23.60</td></tr>
            <tr><td colspan="2"><b>Claim Totals</b></td><td class="num"><b>2,115.00</b></td><td class="num"><b>1,130.00</b></td><td class="num"><b>704.00</b></td><td class="num"><b>250.00</b></td><td class="num"><b>176.00</b></td><td class="num"><b>426.00</b></td></tr>
          </tbody>
        </table>
        <div class="footer"><span>Network Savings: $985.00</span><span>Appeals must be submitted within 180 days.</span></div>
        """)

    if doc_id == "eb2_identity_personal_id_reg_001":
        return _wrap_html("Specimen ID Card", """
        <div style="max-width:540px;margin:24px auto;border:2px solid #2b6cb0;border-radius:12px;padding:18px;background:linear-gradient(135deg,#ebf8ff 0%,#ffffff 55%,#fefcbf 100%);position:relative;">
          <div style="display:flex;justify-content:space-between;align-items:center;border-bottom:2px solid #2b6cb0;padding-bottom:8px;margin-bottom:12px;">
            <div><div style="font-size:16px;font-weight:800;color:#1a365d">在留カード &nbsp; RESIDENCE CARD</div><div style="font-size:10px;color:#2b6cb0">日本国政府 / GOVERNMENT OF JAPAN (見本 SPECIMEN)</div></div>
            <div style="font-size:12px;font-weight:700;color:#c53030;border:2px solid #c53030;padding:2px 8px;border-radius:4px;">見本 SPECIMEN</div>
          </div>
          <div style="display:grid;grid-template-columns:1fr 120px;gap:14px;">
            <div>
              <div style="margin-bottom:6px"><span class="sub">番号 / Card No.:</span> <b>AB12345678CD</b></div>
              <div style="margin-bottom:6px"><span class="sub">氏名 / Name:</span> <b>TANAKA KENJI (田中 健司)</b></div>
              <div style="margin-bottom:6px"><span class="sub">生年月日 / Date of Birth:</span> <b>1991年04月18日</b> &nbsp; <span class="sub">性別 / Sex:</span> <b>M</b></div>
              <div style="margin-bottom:6px"><span class="sub">国籍・地域 / Nationality:</span> <b>CANADA (カナダ)</b></div>
              <div style="margin-bottom:6px"><span class="sub">住居地 / Address:</span> <b>東京都渋谷区神南1-22-8 パークハイツ402</b></div>
              <div style="margin-bottom:6px"><span class="sub">在留資格 / Status:</span> <b>技術・人文知識・国際業務 (Engineer)</b></div>
              <div><span class="sub">在留期間 (満了日) / Period of Stay:</span> <b>3年 (2028年06月30日まで)</b></div>
            </div>
            <div style="border:1px dashed #718096;border-radius:6px;display:flex;align-items:center;justify-content:center;background:#edf2f7;color:#4a5568;font-size:11px;text-align:center;height:145px;">SPECIMEN<br>PHOTO<br>見本写真</div>
          </div>
          <div style="margin-top:10px;padding-top:6px;border-top:1px solid #bee3f8;display:flex;justify-content:space-between;font-size:9.5px;color:#4a5568">
            <span>就労制限の有無: 在留資格に基づく就労活動のみ可</span>
            <span>有効期限: 2028年06月30日</span>
          </div>
        </div>
        """)

    if doc_id == "eb2_transactional_invoice_003":
        return _wrap_html("Facture", """
        <div class="header">
          <div><div class="brand">ATELIER LUMIÈRE &amp; OPTIQUE SAS</div><div class="sub">42 Boulevard Haussmann, 75009 Paris, France<br>SIRET: 812 490 331 00024 | TVA Intracom: FR48812490331</div></div>
          <div style="text-align:right"><div class="title">Facture</div><div class="sub">N° Facture: FAC-2025-0914<br>Date d'émission: 18/09/2025 | Échéance: 18/10/2025</div></div>
        </div>
        <div class="grid2">
          <div class="box"><h4>Client</h4><b>Studio Architecture Valois SARL</b><br>15 Rue du Faubourg Saint-Antoine<br>75011 Paris, France<br>Réf. Commande: BC-2025-338</div>
          <div class="box"><h4>Conditions de Règlement</h4>Virement SEPA à 30 jours fin de mois<br>IBAN: FR76 3000 4028 3700 0104 9281 742<br>BIC: BNPAFRPPXXX</div>
        </div>
        <table>
          <thead><tr><th>Réf.</th><th>Désignation</th><th class="num">Qté</th><th class="num">P.U. HT (€)</th><th class="num">TVA</th><th class="num">Total HT (€)</th></tr></thead>
          <tbody>
            <tr><td>LED-400K</td><td>Rail d'éclairage architectural LED 4000K (2m)</td><td class="num">14</td><td class="num">185.00</td><td class="num">20%</td><td class="num">2,590.00</td></tr>
            <tr><td>DRV-120D</td><td>Driver DALI-2 dimmable 120W</td><td class="num">7</td><td class="num">94.50</td><td class="num">20%</td><td class="num">661.50</td></tr>
            <tr><td>INS-FORF</td><td>Forfait étude photométrique et mise en service</td><td class="num">1</td><td class="num">850.00</td><td class="num">20%</td><td class="num">850.00</td></tr>
            <tr><td>LIV-IDF</td><td>Livraison sécurisée Île-de-France</td><td class="num">1</td><td class="num">75.00</td><td class="num">20%</td><td class="num">75.00</td></tr>
          </tbody>
        </table>
        <table class="totals">
          <tr><td>Total HT</td><td class="num">4,176.50 €</td></tr>
          <tr><td>TVA (20.0%)</td><td class="num">835.30 €</td></tr>
          <tr class="grand"><td>Net à Payer TTC</td><td class="num">5,011.80 €</td></tr>
        </table>
        """)

    if doc_id == "eb2_transactional_shipping_logistics_001":
        return _wrap_html("Guía Aérea / Waybill", """
        <div class="header">
          <div><div class="brand">ANDINA CARGO EXPRESS S.A.</div><div class="sub">Aeropuerto Internacional El Dorado, Terminal de Carga 2, Bogotá, Colombia</div></div>
          <div style="text-align:right"><div class="title">Guía Aérea / Air Waybill</div><div class="sub">AWB No: 729-48102934<br>Fecha: 07/10/2025 | Servicio: Prioritario</div></div>
        </div>
        <div class="grid2">
          <div class="box"><h4>Remitente / Shipper</h4><b>Flores de la Sabana Ltda.</b><br>Km 14 Autopista Norte, Chía, Cundinamarca<br>NIT: 900.418.293-1</div>
          <div class="box"><h4>Destinatario / Consignee</h4><b>Miami Fresh Floral Imports LLC</b><br>7840 NW 25th St, Suite 104, Doral, FL 33122, USA<br>Tel: +1 (305) 555-0183</div>
        </div>
        <div class="grid3">
          <div class="box"><h4>Ruta</h4>Origen: BOG (Bogotá)<br>Destino: MIA (Miami)</div>
          <div class="box"><h4>Vuelo / Flight</h4>AV-006 / 07 OCT 2025<br>Temperatura: 2°C – 4°C</div>
          <div class="box"><h4>Flete</h4>Prepaid (Pagado)<br>Valor Declarado: USD 14,820.00</div>
        </div>
        <table>
          <thead><tr><th>Piezas</th><th>Descripción de Mercancía</th><th>HS Code</th><th class="num">Peso Bruto (kg)</th><th class="num">Tarifa (USD/kg)</th><th class="num">Total (USD)</th></tr></thead>
          <tbody>
            <tr><td>42</td><td>Rosas frescas cortadas (Cajas QB, 60cm)</td><td>0603.11.00</td><td class="num">630.0</td><td class="num">2.15</td><td class="num">1,354.50</td></tr>
            <tr><td>18</td><td>Claveles estándar surtidos (Cajas HB)</td><td>0603.12.00</td><td class="num">252.0</td><td class="num">2.15</td><td class="num">541.80</td></tr>
            <tr><td><b>60</b></td><td><b>Total Carga Perecedera</b></td><td></td><td class="num"><b>882.0</b></td><td></td><td class="num"><b>1,896.30</b></td></tr>
          </tbody>
        </table>
        """)

    if doc_id == "eb2_transactional_shipping_logistics_002":
        return _wrap_html("Bill of Lading", """
        <div class="header">
          <div><div class="brand">PACIFIC INTERMODAL FREIGHT</div><div class="sub">Straight Bill of Lading — Short Form (Non-Negotiable) | SCAC: PIMF</div></div>
          <div style="text-align:right"><div class="title">Bill of Lading</div><div class="sub">BOL #: BOL-2025-774821<br>Ship Date: 10/11/2025 | PRO #: 90418273</div></div>
        </div>
        <div class="grid2">
          <div class="box"><h4>Shipper</h4><b>Cascade Solar Components Inc.</b><br>2200 Port Industrial Rd, Tacoma, WA 98421<br>PO Reference: PO-88291</div>
          <div class="box"><h4>Consignee</h4><b>Desert Sun Energy Depot</b><br>4810 W Buckeye Rd, Phoenix, AZ 85043<br>Freight Terms: Collect | Trailer #: TRL-53092</div>
        </div>
        <table>
          <thead><tr><th>Handling Units</th><th>Pkg Type</th><th>HM</th><th>Commodity Description</th><th>NMFC Class</th><th class="num">Weight (lbs)</th></tr></thead>
          <tbody>
            <tr><td>12</td><td>Pallets</td><td>No</td><td>Monocrystalline Photovoltaic Modules 450W (36/pallet)</td><td>Class 70</td><td class="num">18,240</td></tr>
            <tr><td>4</td><td>Crates</td><td>No</td><td>String Inverters 50kW Three-Phase</td><td>Class 85</td><td class="num">1,960</td></tr>
            <tr><td>2</td><td>Pallets</td><td>No</td><td>Aluminum Racking Rails &amp; Mounting Clamps</td><td>Class 60</td><td class="num">2,410</td></tr>
            <tr><td><b>18</b></td><td colspan="4"><b>Total Shipment Weight (Seal #SL-884120)</b></td><td class="num"><b>22,610</b></td></tr>
          </tbody>
        </table>
        <div class="footer"><span>Driver Signature: R. Morales (10/11/2025)</span><span>Received in good order except as noted.</span></div>
        """)

    if doc_id == "eb2_transactional_shipping_logistics_003":
        pages = []
        for pno in range(1, 4):
            rows = "".join(
                f"<tr><td>SKU-{pno}{k:03d}</td><td>Industrial Valve Assembly Model V-{pno}0{k} (SS316)</td><td>Box {pno}-{k}</td><td class='num'>{10 + k * 2}</td><td class='num'>{14.5 + k:.1f}</td><td class='num'>{(10+k*2)*1.2:.1f}</td></tr>"
                for k in range(1, 9)
            )
            br = '<div class="page-break"></div>' if pno > 1 else ""
            pages.append(f"""{br}
            <div class="header">
              <div><div class="brand">GREAT LAKES FLOW CONTROLS</div><div class="sub">Commercial Packing List | Container #MSCU-492817-4 | Export Invoice #EXP-2025-610</div></div>
              <div style="text-align:right"><div class="title">Packing List</div><div class="sub">Page {pno} of 3 | Date: 10/09/2025</div></div>
            </div>
            <table><thead><tr><th>Item SKU</th><th>Description</th><th>Carton ID</th><th class="num">Qty (pcs)</th><th class="num">Gross Wt (kg)</th><th class="num">Net Wt (kg)</th></tr></thead><tbody>{rows}</tbody></table>
            """)
        pages.append('<div class="box"><h4>Shipment Totals (All 3 Pages)</h4>Total Cartons: 24 | Total Pieces: 456 | Total Gross Weight: 456.0 kg | Incoterms: CIF Rotterdam</div>')
        return _wrap_html("Packing List", "".join(pages))

    if doc_id == "eb2_transactional_po_quote_001":
        return _wrap_html("Purchase Order", """
        <div class="header">
          <div><div class="brand">CITY OF BOULDER — PROCUREMENT OFFICE</div><div class="sub">1777 Broadway, Boulder, CO 80302 | procurement@boulder.example.gov</div></div>
          <div style="text-align:right"><div class="title">Purchase Order</div><div class="sub">PO Number: PO-2025-04819<br>Order Date: 09/22/2025 | Terms: Net 30</div></div>
        </div>
        <div class="grid2">
          <div class="box"><h4>Vendor</h4><b>Rocky Mountain Safety Equipment Inc.</b><br>1190 Commerce Dr, Aurora, CO 80011<br>Vendor ID: VND-003812</div>
          <div class="box"><h4>Ship To</h4><b>Municipal Water Treatment Plant #2</b><br>5605 N 63rd St, Boulder, CO 80301<br>Attn: Elena Vasquez | Delivery By: 10/15/2025</div>
        </div>
        <table>
          <thead><tr><th>Line</th><th>Part Number</th><th>Description</th><th class="num">Qty</th><th>UOM</th><th class="num">Unit Price</th><th class="num">Extended</th></tr></thead>
          <tbody>
            <tr><td>1</td><td>RMS-4GAS-PRO</td><td>Multi-Gas Confined Space Detector (O2/LEL/CO/H2S)</td><td class="num">6</td><td>EA</td><td class="num">745.00</td><td class="num">4,470.00</td></tr>
            <tr><td>2</td><td>RMS-CAL-CYL</td><td>4-Gas Calibration Cylinder 58L w/ Regulator</td><td class="num">4</td><td>EA</td><td class="num">185.50</td><td class="num">742.00</td></tr>
            <tr><td>3</td><td>RMS-HARN-XL</td><td>Full-Body Retrieval Harness (ANSI Z359.11)</td><td class="num">10</td><td>EA</td><td class="num">162.00</td><td class="num">1,620.00</td></tr>
          </tbody>
        </table>
        <table class="totals">
          <tr><td>Subtotal</td><td class="num">$6,832.00</td></tr>
          <tr><td>Tax (Tax-Exempt Municipal Entity)</td><td class="num">$0.00</td></tr>
          <tr><td>Shipping &amp; Handling</td><td class="num">$145.00</td></tr>
          <tr class="grand"><td>Total Authorized PO</td><td class="num">$6,977.00</td></tr>
        </table>
        """)

    if doc_id == "eb2_transactional_po_quote_002":
        return _wrap_html("Sales Quotation", """
        <div class="header">
          <div><div class="brand">APEX CNC TOOLING SYSTEMS</div><div class="sub">7400 Industrial Blvd, Milwaukee, WI 53224 | quotes@apexcnc.example.com</div></div>
          <div style="text-align:right"><div class="title">Sales Quotation</div><div class="sub">Quote #: QT-2025-11904<br>Date: 10/03/2025 | Valid Until: 11/02/2025</div></div>
        </div>
        <div class="grid2">
          <div class="box"><h4>Prepared For</h4><b>Midwest Precision Aerospace LLC</b><br>Attn: David Kowalski<br>3100 Airport Rd, Rockford, IL 61109</div>
          <div class="box"><h4>Quote Terms</h4>Lead Time: 3–4 Weeks ARO<br>Payment: 50% Deposit, Net 30 Balance<br>FOB: Origin (Milwaukee, WI)</div>
        </div>
        <table>
          <thead><tr><th>Item</th><th>Model</th><th>Description</th><th class="num">Qty</th><th class="num">Unit Price</th><th class="num">Total</th></tr></thead>
          <tbody>
            <tr><td>1</td><td>AX-500-SP</td><td>High-Speed HSK-A63 Milling Spindle 24,000 RPM</td><td class="num">1</td><td class="num">14,800.00</td><td class="num">14,800.00</td></tr>
            <tr><td>2</td><td>AX-COOL-20</td><td>Closed-Loop Spindle Chiller Unit 2.0 kW</td><td class="num">1</td><td class="num">2,350.00</td><td class="num">2,350.00</td></tr>
            <tr><td>3</td><td>AX-INST-01</td><td>On-Site Commissioning &amp; Alignment (2 Days)</td><td class="num">1</td><td class="num">1,900.00</td><td class="num">1,900.00</td></tr>
          </tbody>
        </table>
        <table class="totals">
          <tr><td>Subtotal</td><td class="num">$19,050.00</td></tr>
          <tr><td>Volume Discount (5% Equipment)</td><td class="num">-$857.50</td></tr>
          <tr class="grand"><td>Quoted Total (USD)</td><td class="num">$18,192.50</td></tr>
        </table>
        """)

    if doc_id == "eb2_transactional_utility_bill_001":
        return _wrap_html("Utility Bill", """
        <div class="header">
          <div><div class="brand">PACIFIC COAST ENERGY &amp; GAS</div><div class="sub">Customer Service: 1-800-555-0139 | pceg.example.com</div></div>
          <div style="text-align:right"><div class="title">Monthly Utility Statement</div><div class="sub">Account #: 4092-8814-03<br>Bill Date: 10/08/2025 | Due Date: 10/29/2025</div></div>
        </div>
        <div class="grid2">
          <div class="box"><h4>Service Address</h4><b>Rachel Kim</b><br>1428 Oakwood Terrace, Apt 3C<br>San Jose, CA 95125</div>
          <div class="box"><h4>Amount Due</h4>Previous Balance: $164.12<br>Payment Received (09/25): -$164.12<br>Current Charges: <b>$178.46</b><br><b>Total Amount Due by 10/29/2025: $178.46</b></div>
        </div>
        <table>
          <thead><tr><th>Service</th><th>Meter #</th><th>Billing Period</th><th class="num">Usage</th><th class="num">Rate</th><th class="num">Charge</th></tr></thead>
          <tbody>
            <tr><td>Electric – Tier 1 Baseline</td><td>E-8841209</td><td>09/06 – 10/05 (30 days)</td><td class="num">310 kWh</td><td class="num">$0.3200</td><td class="num">$99.20</td></tr>
            <tr><td>Electric – Tier 2 Above Baseline</td><td>E-8841209</td><td>09/06 – 10/05 (30 days)</td><td class="num">118 kWh</td><td class="num">$0.4100</td><td class="num">$48.38</td></tr>
            <tr><td>Natural Gas – Residential</td><td>G-4410293</td><td>09/06 – 10/05 (30 days)</td><td class="num">14 therms</td><td class="num">$1.6200</td><td class="num">$22.68</td></tr>
            <tr><td>Municipal Utility Tax &amp; Regulatory Fees</td><td>—</td><td>—</td><td class="num">—</td><td class="num">—</td><td class="num">$8.20</td></tr>
          </tbody>
        </table>
        """)

    if doc_id == "eb2_education_exam_coursework_001":
        return _wrap_html("定期試験問題", """
        <div class="header">
          <div><div class="brand">東都工科大学 情報工学部</div><div class="sub">2025年度 前期定期試験 | 科目コード: CS-304</div></div>
          <div style="text-align:right"><div class="title">データ構造とアルゴリズム 試験問題</div><div class="sub">試験時間: 90分 | 満点: 100点 | 持込不可</div></div>
        </div>
        <div class="box" style="margin-bottom:12px"><b>注意事項:</b> 全4問すべて解答すること。計算量については Big-O 記法を用いて明記すること。</div>
        <h3>第1問（配点 25点）：計算量と漸化式</h3>
        <p>次の再帰アルゴリズムの漸化式 T(n) = 2T(n/2) + n log n をマスター定理または再帰木を用いて解き、漸近的計算量を求めよ。また、クイックソートの平均計算量と最悪計算量の違いが生じる理由を100字以内で説明せよ。</p>
        <h3>第2問（配点 25点）：グラフ探索と最短経路</h3>
        <p>重み付き有向グラフ G=(V,E) において、負の重みを持つ辺が存在する場合にダイクストラ法が正しく動作しない具体例を頂点数4以上で示せ。さらにベルマン・フォード法の計算量 O(|V||E|) を導出せよ。</p>
        <div class="page-break"></div>
        <h3>第3問（配点 25点）：動的計画法</h3>
        <p>容量 W=10 のナップサックに対し、以下の品物リストから価値の合計を最大化する選択と最大価値を求めよ。</p>
        <table><thead><tr><th>品物ID</th><th>重量 w</th><th>価値 v</th></tr></thead><tbody>
          <tr><td>A</td><td class="num">3</td><td class="num">14</td></tr>
          <tr><td>B</td><td class="num">4</td><td class="num">18</td></tr>
          <tr><td>C</td><td class="num">5</td><td class="num">22</td></tr>
          <tr><td>D</td><td class="num">6</td><td class="num">28</td></tr>
        </tbody></table>
        <h3>第4問（配点 25点）：ハッシュ表と衝突解決</h3>
        <p>サイズ m=11 のハッシュ表にキー集合 {22, 1, 13, 11, 24, 33, 18} を順次挿入する。ハッシュ関数 h(k) = k mod 11 とし、線形走査法を用いた場合の最終的な配列状態と平均探索回数を示せ。</p>
        """)

    if doc_id == "eb2_education_academic_record_001":
        return _wrap_html("Official Academic Transcript", """
        <div class="header">
          <div><div class="brand">MIDWESTERN STATE UNIVERSITY</div><div class="sub">Office of the Registrar | 200 University Hall, Madison, WI 53706</div></div>
          <div style="text-align:right"><div class="title">Official Academic Transcript</div><div class="sub">Issued: 06/12/2025 | Transcript ID: TR-2025-90418</div></div>
        </div>
        <div class="grid2">
          <div class="box"><h4>Student</h4><b>Maya L. Patel</b> (Sample Record)<br>Student ID: 904-118-274<br>Degree Awarded: B.S. in Applied Mathematics (05/18/2025)</div>
          <div class="box"><h4>Summary Totals</h4>Total Credits Attempted: 124.0<br>Total Credits Earned: 124.0<br>Cumulative GPA: <b>3.82 / 4.00</b> (Magna Cum Laude)</div>
        </div>
        <table>
          <thead><tr><th>Term</th><th>Course</th><th>Title</th><th class="num">Credits</th><th>Grade</th><th class="num">Quality Pts</th></tr></thead>
          <tbody>
            <tr><td>Fall 2024</td><td>MATH 421</td><td>Real Analysis I</td><td class="num">4.0</td><td>A</td><td class="num">16.0</td></tr>
            <tr><td>Fall 2024</td><td>STAT 410</td><td>Probability &amp; Stochastic Processes</td><td class="num">3.0</td><td>A-</td><td class="num">11.1</td></tr>
            <tr><td>Fall 2024</td><td>CS 440</td><td>Machine Learning Foundations</td><td class="num">4.0</td><td>A</td><td class="num">16.0</td></tr>
            <tr><td>Spring 2025</td><td>MATH 465</td><td>Numerical Optimization</td><td class="num">3.0</td><td>A</td><td class="num">12.0</td></tr>
            <tr><td>Spring 2025</td><td>STAT 452</td><td>Bayesian Statistical Inference</td><td class="num">3.0</td><td>B+</td><td class="num">9.9</td></tr>
            <tr><td>Spring 2025</td><td>MATH 499</td><td>Senior Honors Thesis</td><td class="num">3.0</td><td>A</td><td class="num">12.0</td></tr>
          </tbody>
        </table>
        """)

    if doc_id == "eb2_education_academic_record_002":
        return _wrap_html("Course Syllabus", """
        <div class="header">
          <div><div class="brand">PACIFIC INSTITUTE OF TECHNOLOGY</div><div class="sub">Department of Electrical &amp; Computer Engineering | Fall 2025</div></div>
          <div style="text-align:right"><div class="title">Course Syllabus</div><div class="sub">ECE 512: Embedded Systems Design<br>Credits: 4.0 | Mon/Wed 10:00–11:50 AM</div></div>
        </div>
        <div class="grid2">
          <div class="box"><h4>Instructor</h4><b>Prof. Alan G. Okafor, Ph.D.</b><br>Office: Engineering Hall 412<br>Office Hours: Tue/Thu 2:00–3:30 PM</div>
          <div class="box"><h4>Prerequisites &amp; Room</h4>Prerequisites: ECE 310, CS 220<br>Lecture Hall: Gates 104<br>Lab Section: Robotics Lab 210</div>
        </div>
        <table>
          <thead><tr><th>Assessment Component</th><th class="num">Weight</th><th>Schedule / Due</th></tr></thead>
          <tbody>
            <tr><td>Weekly Lab Assignments (8 labs)</td><td class="num">35%</td><td>Fridays 11:59 PM</td></tr>
            <tr><td>Midterm Examination</td><td class="num">20%</td><td>October 22, 2025</td></tr>
            <tr><td>Final Hardware Capstone Project</td><td class="num">30%</td><td>December 10, 2025</td></tr>
            <tr><td>Final Written Exam</td><td class="num">15%</td><td>December 16, 2025</td></tr>
          </tbody>
        </table>
        <div class="box"><h4>Required Hardware Kit</h4>STM32F407 Discovery Board, Logic Analyzer (8-ch), I2C IMU Sensor Module (supplied by ECE Lab).</div>
        """)

    if doc_id == "eb2_legal_contract_001":
        pages = ["""
        <div class="header">
          <div><div class="brand">CONTRAT DE PRESTATION DE SERVICES INFORMATIQUES</div><div class="sub">Référence: CPS-2025-FR-084 | Soumis au droit français</div></div>
          <div style="text-align:right"><div class="title">Contrat Cadre</div><div class="sub">Date d'effet: 01/10/2025<br>Durée initiale: 24 mois</div></div>
        </div>
        <div class="grid2">
          <div class="box"><h4>Le Client</h4><b>Hexagone Logistique SA</b><br>120 Avenue Charles de Gaulle, 92200 Neuilly-sur-Seine<br>RCS Nanterre 482 190 441 | Représenté par: M. Julien Mercier (DG)</div>
          <div class="box"><h4>Le Prestataire</h4><b>Nordic Cloud Consulting France SAS</b><br>8 Rue de la Bourse, 75002 Paris<br>RCS Paris 891 340 218 | Représenté par: Mme Camille Laurent</div>
        </div>
        <h3>Article 1 — Objet du Contrat</h3>
        <p>Le présent contrat a pour objet la fourniture de prestations d'architecture cloud, de migration de bases de données PostgreSQL et de support applicatif de niveau 3 pour la plateforme logistique du Client.</p>
        <h3>Article 2 — Conditions Financières</h3>
        <table><thead><tr><th>Lot</th><th>Prestation</th><th class="num">Montant HT (€)</th><th>Facturation</th></tr></thead><tbody>
          <tr><td>Lot 1</td><td>Audit d'architecture &amp; plan de migration</td><td class="num">18,500.00</td><td>À la validation du livrable</td></tr>
          <tr><td>Lot 2</td><td>Migration production &amp; tests de charge</td><td class="num">42,000.00</td><td>50% démarrage / 50% recette</td></tr>
          <tr><td>Lot 3</td><td>TMA et astreinte 24/7 (forfait annuel)</td><td class="num">24,000.00</td><td>Trimestrielle terme échu</td></tr>
        </tbody></table>
        """]
        for art in range(3, 8):
            pages.append(f"""<div class="page-break"></div>
            <h3>Article {art} — Clauses Contractuelles ({['Niveaux de Service (SLA)', 'Confidentialité & RGPD', 'Propriété Intellectuelle', 'Responsabilité & Assurance', 'Résiliation & Litiges'][art-3]})</h3>
            <p><b>{art}.1 Engagements :</b> Le Prestataire s'engage à respecter une disponibilité mensuelle de 99,90 % sur les environnements de production et un temps de prise en charge inférieur à 30 minutes pour tout incident critique (P1). Les pénalités de retard sont plafonnées à 10 % de la redevance trimestrielle concernée.</p>
            <p><b>{art}.2 Conformité :</b> Les parties se conforment au Règlement (UE) 2016/679 (RGPD). Les données hébergées demeurent exclusivement au sein de l'Union européenne (région Paris / Francfort). En cas de litige non résolu amiablement sous 30 jours, le Tribunal de Commerce de Paris est seul compétent.</p>
            <div class="footer"><span>Contrat CPS-2025-FR-084</span><span>Page {art - 1} sur 6</span></div>
            """)
        return _wrap_html("Contrat FR", "".join(pages))

    if doc_id == "eb2_legal_court_litigation_001":
        pages = ["""
        <div class="header">
          <div><div class="brand">東京地方裁判所 民事第12部</div><div class="sub">令和7年(ワ)第14829号 損害賠償請求事件（架空・検証用モデル）</div></div>
          <div style="text-align:right"><div class="title">判決書</div><div class="sub">言渡日: 令和7年9月26日<br>口頭弁論終結日: 令和7年7月18日</div></div>
        </div>
        <div class="grid2">
          <div class="box"><h4>原告</h4><b>株式会社あおば精密機器</b><br>東京都大田区蒲田5-12-4<br>代表取締役 佐藤 隆一</div>
          <div class="box"><h4>被告</h4><b>関東物流システム株式会社</b><br>神奈川県川崎市川崎区東田町8-1<br>代表取締役 高橋 誠</div>
        </div>
        <h3>主文</h3>
        <p>1. 被告は、原告に対し、金 <b>4,850,000円</b> 及びこれに対する令和6年11月1日から支払済みまで年3分の割合による金員を支払え。<br>2. 原告のその余の請求を棄却する。<br>3. 訴訟費用はこれを5分し、その4を被告の負担とし、その余を原告の負担とする。</p>
        """]
        for pno in range(2, 7):
            pages.append(f"""<div class="page-break"></div>
            <h3>第{pno} 事実及び理由（抜粋 {pno}/6）</h3>
            <p>原告は、令和6年8月14日、被告との間で精密光学検査装置2台（契約金額合計 12,000,000円）の運送契約を締結した。被告の担当運転手は同年8月20日の搬入作業中、フォークリフト操作の過失により1台を転倒させ、光学ユニットを破損させた。修理見積額は 4,350,000円、代替機賃借料は 500,000円と認定される。</p>
            <table><thead><tr><th>損害項目</th><th class="num">請求額（円）</th><th class="num">認容額（円）</th></tr></thead><tbody>
              <tr><td>修理費用（光学ユニット交換）</td><td class="num">4,350,000</td><td class="num">4,350,000</td></tr>
              <tr><td>代替機レンタル費用（20日間）</td><td class="num">500,000</td><td class="num">500,000</td></tr>
              <tr><td>逸失利益（納期遅延）</td><td class="num">1,200,000</td><td class="num">0</td></tr>
            </tbody></table>
            <div class="footer"><span>令和7年(ワ)第14829号</span><span>{pno} / 6 頁</span></div>
            """)
        return _wrap_html("判決書", "".join(pages))

    if doc_id == "eb2_technical_datasheet_spec_001":
        pages = ["""
        <div class="header">
          <div><div class="brand">ALPEN SENSORIK GMBH</div><div class="sub">Technisches Datenblatt | Rev. 3.2 (09/2025) | Industrielle Druckmesstechnik</div></div>
          <div style="text-align:right"><div class="title">Drucktransmitter AS-P400</div><div class="sub">Bestellnummer: AS-P400-16B-M12<br>Schutzart: IP67 / IP69K</div></div>
        </div>
        <div class="box"><h4>Produktbeschreibung</h4>Piezoresistiver Edelstahl-Drucktransmitter mit vollverschweißter 316L-Membran für Hydraulik-, Pneumatik- und Prozessanwendungen bis 16 bar.</div>
        <table><thead><tr><th>Parameter</th><th>Wert</th><th>Einheit / Norm</th></tr></thead><tbody>
          <tr><td>Messbereich</td><td>0 ... 16</td><td>bar (relativ)</td></tr>
          <tr><td>Versorgungsspannung</td><td>10 ... 30</td><td>V DC</td></tr>
          <tr><td>Ausgangssignal</td><td>4 ... 20</td><td>mA (2-Leiter)</td></tr>
          <tr><td>Genauigkeit (bei 25 °C)</td><td>&le; &plusmn;0,25</td><td>% FS (IEC 61298-2)</td></tr>
          <tr><td>Mediumstemperatur</td><td>-40 ... +125</td><td>°C</td></tr>
          <tr><td>Prozessanschluss</td><td>G 1/4 A</td><td>DIN EN ISO 1179-2</td></tr>
          <tr><td>Elektrischer Anschluss</td><td>M12x1, 4-polig</td><td>IEC 61076-2-101</td></tr>
        </tbody></table>
        """]
        for pno in range(2, 7):
            pages.append(f"""<div class="page-break"></div>
            <h3>Abschnitt {pno}: Kennlinien, EMV &amp; Maßzeichnungen (Seite {pno}/6)</h3>
            <p>Langzeitstabilität: &le; &plusmn;0,15 % FS/Jahr. Berstdruck: 80 bar. Zulassungen: CE (2014/30/EU), RoHS, UL 61010-1. Ansprechzeit t90: &lt; 2 ms.</p>
            <table><thead><tr><th>Variante</th><th>Messbereich</th><th>Überlastgrenze</th><th>Ausgang</th></tr></thead><tbody>
              <tr><td>AS-P400-06B</td><td>0 ... 6 bar</td><td>18 bar</td><td>4 ... 20 mA</td></tr>
              <tr><td>AS-P400-16B</td><td>0 ... 16 bar</td><td>48 bar</td><td>4 ... 20 mA</td></tr>
              <tr><td>AS-P400-40B</td><td>0 ... 40 bar</td><td>100 bar</td><td>0 ... 10 V</td></tr>
            </tbody></table>
            <div class="footer"><span>Alpen Sensorik GmbH — AS-P400</span><span>Seite {pno} von 6</span></div>
            """)
        return _wrap_html("Technisches Datenblatt", "".join(pages))

    if doc_id == "eb2_technical_inspection_maintenance_001":
        pages = ["""
        <div class="header">
          <div><div class="brand">SUMMIT BUILDING SYSTEMS INSPECTION</div><div class="sub">Annual Mechanical &amp; Fire Life-Safety Inspection Report</div></div>
          <div style="text-align:right"><div class="title">Inspection Report</div><div class="sub">Report #: INS-2025-4412<br>Inspection Date: 09/17/2025</div></div>
        </div>
        <div class="grid2">
          <div class="box"><h4>Facility</h4><b>Oakridge Medical Office Plaza</b><br>920 Oakridge Blvd, Raleigh, NC 27609<br>Building Area: 64,000 sq ft (4 Floors)</div>
          <div class="box"><h4>Inspector &amp; Overall Status</h4>Inspector: Thomas G. Vance, PE (#NC-041892)<br>Overall Rating: <b>PASS WITH MINOR DEFICIENCIES</b><br>Re-Inspection Due: 11/01/2025</div>
        </div>
        <table><thead><tr><th>Asset ID</th><th>Equipment</th><th>Location</th><th>Status</th><th>Finding / Action Required</th></tr></thead><tbody>
          <tr><td>RTU-01</td><td>Carrier 40-Ton Rooftop Chiller</td><td>Roof North</td><td>PASS</td><td>Refrigerant pressures &amp; amps nominal.</td></tr>
          <tr><td>RTU-02</td><td>Carrier 40-Ton Rooftop Chiller</td><td>Roof South</td><td>DEFICIENT</td><td>Condenser fan belt frayed; replace within 30 days.</td></tr>
          <tr><td>FP-101</td><td>Main Fire Pump (750 GPM)</td><td>Basement Mech</td><td>PASS</td><td>Churn test 118 PSI; controller logs verified.</td></tr>
          <tr><td>GEN-01</td><td>250kW Diesel Emergency Generator</td><td>West Pad</td><td>PASS</td><td>2-hr load bank test completed at 80% load.</td></tr>
          <tr><td>FD-304</td><td>Fire/Smoke Damper Corridor 3B</td><td>Floor 3</td><td>DEFICIENT</td><td>Actuator failed closure test; repair required.</td></tr>
        </tbody></table>
        """,
        """<div class="page-break"></div><h3>Section 2: Detailed Electrical &amp; Airflow Measurements</h3>
        <table><thead><tr><th>Unit</th><th>Supply Temp (°F)</th><th>Return Temp (°F)</th><th>Static Pressure (in WC)</th><th>Amp Draw (L1/L2/L3)</th></tr></thead><tbody>
          <tr><td>RTU-01</td><td class="num">53.2</td><td class="num">72.8</td><td class="num">1.15</td><td class="num">42.1 / 41.8 / 42.4</td></tr>
          <tr><td>RTU-02</td><td class="num">56.8</td><td class="num">73.1</td><td class="num">0.94</td><td class="num">44.9 / 44.2 / 45.1</td></tr>
          <tr><td>AHU-03</td><td class="num">54.0</td><td class="num">71.5</td><td class="num">1.08</td><td class="num">18.4 / 18.2 / 18.5</td></tr>
        </tbody></table>
        <div class="footer"><span>Report INS-2025-4412</span><span>Page 2 of 2</span></div>"""]
        return _wrap_html("Inspection Report", "".join(pages))

    if doc_id in ("eb2_healthcare_lab_diagnostic_001", "eb2_healthcare_lab_diagnostic_002"):
        if doc_id.endswith("001"):
            return _wrap_html("Clinical Lab Report", """
            <div class="header">
              <div><div class="brand">PACIFIC CLINICAL DIAGNOSTICS</div><div class="sub">CLIA #: 05D2049182 | 1200 Medical Center Dr, Sacramento, CA 95817</div></div>
              <div style="text-align:right"><div class="title">Laboratory Report</div><div class="sub">Accession #: PCD-25-994182<br>Collected: 10/04/2025 08:15 | Reported: 10/05/2025 14:22</div></div>
            </div>
            <div class="grid2">
              <div class="box"><h4>Patient (Specimen)</h4><b>Sample Patient A. Rivera</b><br>DOB: 03/14/1982 (43y, F)<br>MRN: SMPL-88412</div>
              <div class="box"><h4>Ordering Physician</h4><b>Dr. Samuel K. Osei, MD</b><br>NPI: 1497820314<br>Fasting Status: Fasting (12 hrs)</div>
            </div>
            <table>
              <thead><tr><th>Test Name (Comprehensive Metabolic &amp; Lipid Panel)</th><th class="num">Result</th><th>Units</th><th>Reference Range</th><th>Flag</th></tr></thead>
              <tbody>
                <tr><td>Glucose, Fasting</td><td class="num">108</td><td>mg/dL</td><td>65 – 99</td><td><b>HIGH</b></td></tr>
                <tr><td>Hemoglobin A1c</td><td class="num">5.8</td><td>%</td><td>&lt; 5.7</td><td><b>HIGH</b></td></tr>
                <tr><td>Creatinine, Serum</td><td class="num">0.84</td><td>mg/dL</td><td>0.57 – 1.00</td><td>Normal</td></tr>
                <tr><td>eGFR (CKD-EPI)</td><td class="num">94</td><td>mL/min/1.73m²</td><td>&ge; 60</td><td>Normal</td></tr>
                <tr><td>Total Cholesterol</td><td class="num">214</td><td>mg/dL</td><td>&lt; 200</td><td><b>HIGH</b></td></tr>
                <tr><td>HDL Cholesterol</td><td class="num">58</td><td>mg/dL</td><td>&ge; 50</td><td>Normal</td></tr>
                <tr><td>LDL Cholesterol (Calc)</td><td class="num">132</td><td>mg/dL</td><td>&lt; 100</td><td><b>HIGH</b></td></tr>
                <tr><td>Triglycerides</td><td class="num">120</td><td>mg/dL</td><td>&lt; 150</td><td>Normal</td></tr>
                <tr><td>TSH, High Sensitivity</td><td class="num">2.15</td><td>mIU/L</td><td>0.45 – 4.50</td><td>Normal</td></tr>
              </tbody>
            </table>
            """)
        return _wrap_html("Environmental Water Lab Report", """
        <div class="header">
          <div><div class="brand">ROCKY MOUNTAIN ANALYTICAL LABS</div><div class="sub">EPA Certified Drinking Water Lab #CO00482 | 450 Tech Center Pkwy, Lakewood, CO 80228</div></div>
          <div style="text-align:right"><div class="title">Analytical Test Report</div><div class="sub">Work Order: WO-2025-3184<br>Sampled: 09/19/2025 | Reported: 09/26/2025</div></div>
        </div>
        <div class="grid2">
          <div class="box"><h4>Client</h4><b>Clear Creek Municipal Water District</b><br>PWSID: CO0119204 | Site: Wellhead #3</div>
          <div class="box"><h4>Sample Matrix</h4>Drinking Water (Grab Sample)<br>Received Temp: 3.8 °C | Chain of Custody: Intact</div>
        </div>
        <table>
          <thead><tr><th>Analyte</th><th>EPA Method</th><th class="num">Result</th><th>Units</th><th class="num">MCL Limit</th><th>Compliance</th></tr></thead>
          <tbody>
            <tr><td>Arsenic, Total</td><td>EPA 200.8</td><td class="num">0.0024</td><td>mg/L</td><td class="num">0.010</td><td>PASS</td></tr>
            <tr><td>Lead, Total</td><td>EPA 200.8</td><td class="num">&lt; 0.0005</td><td>mg/L</td><td class="num">0.015</td><td>PASS</td></tr>
            <tr><td>Nitrate (as N)</td><td>EPA 300.0</td><td class="num">3.12</td><td>mg/L</td><td class="num">10.0</td><td>PASS</td></tr>
            <tr><td>Fluoride</td><td>EPA 300.0</td><td class="num">0.78</td><td>mg/L</td><td class="num">4.0</td><td>PASS</td></tr>
            <tr><td>Total Coliform</td><td>SM 9223B</td><td class="num">Absent</td><td>P/A</td><td class="num">Absent</td><td>PASS</td></tr>
          </tbody>
        </table>
        """)

    if doc_id == "eb2_catalogs_price_list_brochure_001":
        pages = []
        for pno in range(1, 4):
            rows = "".join(
                f"<tr><td>HW-{pno}{k:02d}</td><td>Precision Stainless Fastener Kit Tier {pno}-{k}</td><td>Box of {50*k}</td><td class='num'>${18.5*k + pno*10:.2f}</td><td class='num'>${16.2*k + pno*9:.2f}</td></tr>"
                for k in range(1, 9)
            )
            br = '<div class="page-break"></div>' if pno > 1 else ""
            pages.append(f"""{br}<div class="header"><div><div class="brand">HEARTLAND INDUSTRIAL HARDWARE</div><div class="sub">2025 Commercial Price List | Effective October 1, 2025</div></div><div style="text-align:right"><div class="title">Product Price List</div><div class="sub">Page {pno} of 3</div></div></div>
            <table><thead><tr><th>SKU</th><th>Product Name</th><th>Pack Size</th><th class="num">List Price</th><th class="num">10+ Qty Price</th></tr></thead><tbody>{rows}</tbody></table>""")
        return _wrap_html("Price List", "".join(pages))

    if doc_id == "eb2_catalogs_price_list_brochure_002":
        pages = []
        for pno in range(1, 7):
            rows = "".join(
                f"<tr><td>LAB-{pno}{k:02d}</td><td>Borosilicate Lab Glassware / Pipette Series {pno}.{k}</td><td>Case ({6*k} ea)</td><td class='num'>${42.0*k + pno*15:.2f}</td><td>In Stock</td></tr>"
                for k in range(1, 8)
            )
            br = '<div class="page-break"></div>' if pno > 1 else ""
            pages.append(f"""{br}<div class="header"><div><div class="brand">VERITAS SCIENTIFIC SUPPLY</div><div class="sub">2025 Laboratory Equipment Catalog | GSA Contract #GS-07F-9912X</div></div><div style="text-align:right"><div class="title">Catalog Section {pno}</div><div class="sub">Page {pno} of 6</div></div></div>
            <table><thead><tr><th>Catalog #</th><th>Description</th><th>Unit</th><th class="num">Unit Price (USD)</th><th>Availability</th></tr></thead><tbody>{rows}</tbody></table>""")
        return _wrap_html("Lab Catalog", "".join(pages))

    if doc_id == "eb2_catalogs_price_list_brochure_003":
        pages = []
        for pno in range(1, 7):
            rows = "".join(
                f"<tr><td>JP-{pno}{k:02d}</td><td>業務用LED照明・制御モジュール 型番 L{pno}0{k}-JP</td><td>1台</td><td class='num'>¥{12800 + k*2400 + pno*1500:,}</td><td class='num'>¥{int((12800 + k*2400 + pno*1500)*1.1):,}</td></tr>"
                for k in range(1, 8)
            )
            br = '<div class="page-break"></div>' if pno > 1 else ""
            pages.append(f"""{br}<div class="header"><div><div class="brand">株式会社ミライ電機 総合製品カタログ</div><div class="sub">2025年秋版 標準価格表 | 消費税率10%</div></div><div style="text-align:right"><div class="title">製品価格表</div><div class="sub">{pno} / 6 頁</div></div></div>
            <table><thead><tr><th>品番</th><th>製品名・仕様</th><th>単位</th><th class="num">税抜価格</th><th class="num">税込価格</th></tr></thead><tbody>{rows}</tbody></table>""")
        return _wrap_html("製品価格表", "".join(pages))

    if doc_id == "eb2_statements_investment_fund_001":
        pages = ["""
        <div class="header">
          <div><div class="brand">HARBORVIEW ASSET MANAGEMENT</div><div class="sub">Quarterly Fund Fact Sheet | As of September 30, 2025</div></div>
          <div style="text-align:right"><div class="title">US Core Equity ETF (HCEQ)</div><div class="sub">CUSIP: 411511802 | Net Expense Ratio: 0.08%</div></div>
        </div>
        <div class="grid3">
          <div class="box"><h4>Fund Overview</h4>Total Net Assets: <b>$4.82 Billion</b><br>Inception Date: 03/15/2018<br>Benchmark: S&amp;P 500 Index</div>
          <div class="box"><h4>Valuation &amp; Yield</h4>NAV (09/30/2025): <b>$142.68</b><br>30-Day SEC Yield: 1.42%<br>P/E Ratio: 22.4x</div>
          <div class="box"><h4>Performance (Annualized)</h4>1-Year: <b>+18.42%</b><br>3-Year: <b>+12.85%</b><br>5-Year: <b>+14.10%</b></div>
        </div>
        <table><thead><tr><th>Top Holdings</th><th>Ticker</th><th>Sector</th><th class="num">Weight (%)</th><th class="num">Market Value ($M)</th></tr></thead><tbody>
          <tr><td>Microsoft Corp</td><td>MSFT</td><td>Information Technology</td><td class="num">7.12%</td><td class="num">343.2</td></tr>
          <tr><td>Apple Inc</td><td>AAPL</td><td>Information Technology</td><td class="num">6.84%</td><td class="num">329.7</td></tr>
          <tr><td>NVIDIA Corp</td><td>NVDA</td><td>Information Technology</td><td class="num">6.25%</td><td class="num">301.3</td></tr>
          <tr><td>Amazon.com Inc</td><td>AMZN</td><td>Consumer Discretionary</td><td class="num">3.91%</td><td class="num">188.5</td></tr>
          <tr><td>Alphabet Inc Class A</td><td>GOOGL</td><td>Communication Services</td><td class="num">3.44%</td><td class="num">165.8</td></tr>
        </tbody></table>
        """,
        """<div class="page-break"></div><h3>Sector Allocation &amp; Risk Disclosures</h3>
        <table><thead><tr><th>GICS Sector</th><th class="num">Fund Weight</th><th class="num">Benchmark Weight</th></tr></thead><tbody>
          <tr><td>Information Technology</td><td class="num">31.4%</td><td class="num">30.9%</td></tr>
          <tr><td>Financials</td><td class="num">13.2%</td><td class="num">13.1%</td></tr>
          <tr><td>Health Care</td><td class="num">11.8%</td><td class="num">12.0%</td></tr>
          <tr><td>Consumer Discretionary</td><td class="num">10.1%</td><td class="num">10.0%</td></tr>
        </tbody></table>
        <div class="footer"><span>Harborview Asset Management LLC</span><span>Page 2 of 2</span></div>"""]
        return _wrap_html("Fund Fact Sheet", "".join(pages))

    if doc_id == "eb2_insurance_policy_quote_001":
        pages = ["""
        <div class="header">
          <div><div class="brand">EVERGREEN MUTUAL INSURANCE CO.</div><div class="sub">Homeowners Policy Declarations (HO-3 Special Form)</div></div>
          <div style="text-align:right"><div class="title">Policy Declarations</div><div class="sub">Policy #: HO3-2025-884129<br>Term: 11/01/2025 – 11/01/2026</div></div>
        </div>
        <div class="grid2">
          <div class="box"><h4>Named Insured &amp; Property</h4><b>Claire &amp; Owen Brooks</b><br>742 Maplewood Ave, Austin, TX 78704<br>Year Built: 2014 | Construction: Brick Veneer</div>
          <div class="box"><h4>Premium Summary</h4>Annual Base Premium: $2,140.00<br>Wind/Hail Endorsement: $310.00<br>Multi-Policy Discount: -$220.00<br><b>Total Annual Premium: $2,230.00</b></div>
        </div>
        <table><thead><tr><th>Coverage Section</th><th>Description</th><th class="num">Limit of Liability</th><th class="num">Deductible</th></tr></thead><tbody>
          <tr><td>Coverage A</td><td>Dwelling</td><td class="num">$520,000</td><td class="num">$2,500</td></tr>
          <tr><td>Coverage B</td><td>Other Structures</td><td class="num">$52,000</td><td class="num">$2,500</td></tr>
          <tr><td>Coverage C</td><td>Personal Property</td><td class="num">$312,000</td><td class="num">$2,500</td></tr>
          <tr><td>Coverage D</td><td>Loss of Use</td><td class="num">$104,000</td><td class="num">N/A</td></tr>
          <tr><td>Coverage E</td><td>Personal Liability</td><td class="num">$500,000</td><td class="num">N/A</td></tr>
          <tr><td>Coverage F</td><td>Medical Payments to Others</td><td class="num">$5,000</td><td class="num">N/A</td></tr>
        </tbody></table>
        """,
        """<div class="page-break"></div><h3>Mortgagee &amp; Scheduled Endorsements</h3>
        <div class="box"><h4>First Mortgagee</h4>Lone Star Home Lending Corp, ISAOA/ATIMA | Loan #: LSH-9028412</div>
        <table><thead><tr><th>Form Code</th><th>Endorsement Title</th><th class="num">Additional Premium</th></tr></thead><tbody>
          <tr><td>HO-04-90</td><td>Personal Property Replacement Cost</td><td class="num">$145.00</td></tr>
          <tr><td>HO-04-95</td><td>Water Backup &amp; Sump Discharge ($15,000 limit)</td><td class="num">$85.00</td></tr>
        </tbody></table>
        <div class="footer"><span>Policy HO3-2025-884129</span><span>Page 2 of 2</span></div>"""]
        return _wrap_html("Homeowners Declarations", "".join(pages))

    if doc_id == "eb2_real_estate_deed_lease_listing_001":
        pages = ["""
        <div class="header">
          <div><div class="brand">RESIDENTIAL LEASE AGREEMENT</div><div class="sub">State of Colorado Standard Fixed-Term Residential Lease</div></div>
          <div style="text-align:right"><div class="title">Lease Contract</div><div class="sub">Lease ID: RLA-2025-309<br>Executed: 08/15/2025</div></div>
        </div>
        <div class="grid2">
          <div class="box"><h4>Landlord</h4><b>Front Range Residential Holdings LLC</b><br>1600 Wynkoop St, Suite 400, Denver, CO 80202</div>
          <div class="box"><h4>Tenant(s)</h4><b>Natalie R. Gomez &amp; Kevin J. Park</b><br>Premises: 2418 Champa St, Unit 305, Denver, CO 80205</div>
        </div>
        <table><thead><tr><th>Lease Term</th><th>Details</th></tr></thead><tbody>
          <tr><td>Lease Commencement &amp; Expiration</td><td>September 1, 2025 through August 31, 2026 (12 Months)</td></tr>
          <tr><td>Monthly Base Rent</td><td><b>$2,450.00</b> due on the 1st of each month (Late fee: $50 after 7-day grace period)</td></tr>
          <tr><td>Security Deposit</td><td><b>$2,450.00</b> (Refundable within 30 days of lease termination)</td></tr>
          <tr><td>Pet Fee / Parking</td><td>$35.00/mo pet rent (1 dog); $125.00/mo Garage Space #G-19</td></tr>
          <tr><td>Utilities Included</td><td>Water, Sewer, Trash (Tenant pays Electric, Gas, Internet)</td></tr>
        </tbody></table>
        """,
        """<div class="page-break"></div><h3>Additional Covenants &amp; Signatures</h3>
        <p><b>Maintenance &amp; Alterations:</b> Tenant shall maintain premises in clean condition and report plumbing or HVAC defects within 48 hours. No structural alterations without prior written Landlord consent.</p>
        <p><b>Renewal Notice:</b> Either party must provide at least 60 days written notice prior to expiration to terminate or modify lease terms.</p>
        <div class="grid2" style="margin-top:28px"><div class="box">Landlord Signature: ___________________<br>Date: 08/15/2025</div><div class="box">Tenant Signatures: ___________________<br>Date: 08/15/2025</div></div>
        <div class="footer"><span>Lease RLA-2025-309</span><span>Page 2 of 2</span></div>"""]
        return _wrap_html("Residential Lease", "".join(pages))

    if doc_id == "eb2_mixed_packets_multi_doc_bundle_001":
        # 21-page Spanish/French commercial export dossier (Cover + Factura + Packing List + Origin Cert + 17 annex/log pages)
        pages = ["""
        <div class="header">
          <div><div class="brand">DOSSIER D'EXPORTATION MULTI-DOCUMENTS</div><div class="sub">Expédition Internationale #EXP-EU-2025-904 | Iberica Industrial S.L. &rarr; Lyon Mécanique SAS</div></div>
          <div style="text-align:right"><div class="title">Dossier Complet (21 Pages)</div><div class="sub">Date: 15/10/2025 | Incoterm: DAP Lyon</div></div>
        </div>
        <div class="box"><h4>Table des Documents du Dossier</h4>
          1. Page 1: Sommaire du dossier d'exportation<br>
          2. Page 2: Facture Commerciale #FAC-ES-2025-4102 (Montant Total: 38,450.00 EUR)<br>
          3. Page 3: Liste de Colisage (Packing List — 14 Palettes, 4,280 kg)<br>
          4. Page 4: Certificat d'Origine UE (Origine: Espagne)<br>
          5. Pages 5–21: Annexes techniques, contrôles qualité par lot et fiches de traçabilité (Lots L-01 à L-17)
        </div>
        """,
        """<div class="page-break"></div>
        <div class="header"><div><div class="brand">IBERICA INDUSTRIAL S.L.</div><div class="sub">Polígono Industrial Zona Franca, 08040 Barcelona, España | NIF: B64918203</div></div><div style="text-align:right"><div class="title">Factura Comercial</div><div class="sub">Nº: FAC-ES-2025-4102 | Fecha: 15/10/2025</div></div></div>
        <table><thead><tr><th>Código</th><th>Descripción</th><th class="num">Cant.</th><th class="num">Precio Unit. (€)</th><th class="num">Importe (€)</th></tr></thead><tbody>
          <tr><td>ENG-400</td><td>Engranajes helicoidales templados Ø180mm</td><td class="num">120</td><td class="num">185.00</td><td class="num">22,200.00</td></tr>
          <tr><td>EJE-220</td><td>Ejes de transmisión acero 42CrMo4</td><td class="num">65</td><td class="num">250.00</td><td class="num">16,250.00</td></tr>
          <tr><td colspan="4"><b>Total Factura (Exento IVA — Entrega Intracomunitaria)</b></td><td class="num"><b>38,450.00 €</b></td></tr>
        </tbody></table>
        """,
        """<div class="page-break"></div>
        <div class="header"><div><div class="brand">LISTA DE EMPAQUE / PACKING LIST</div></div><div style="text-align:right"><div class="sub">Ref: EXP-EU-2025-904 | Page 3 / 21</div></div></div>
        <table><thead><tr><th>Pallet</th><th>Contenido</th><th class="num">Unidades</th><th class="num">Peso Neto (kg)</th><th class="num">Peso Bruto (kg)</th></tr></thead><tbody>
          <tr><td>P-01 a P-08</td><td>Engranajes helicoidales ENG-400</td><td class="num">120</td><td class="num">2,400</td><td class="num">2,560</td></tr>
          <tr><td>P-09 a P-14</td><td>Ejes de transmisión EJE-220</td><td class="num">65</td><td class="num">1,625</td><td class="num">1,720</td></tr>
          <tr><td colspan="2"><b>Total (14 Palettes)</b></td><td class="num"><b>185</b></td><td class="num"><b>4,025</b></td><td class="num"><b>4,280</b></td></tr>
        </tbody></table>
        """,
        """<div class="page-break"></div>
        <div class="header"><div><div class="brand">CERTIFICAT D'ORIGINE — UNION EUROPÉENNE</div></div><div style="text-align:right"><div class="sub">Certificat Nº: CO-BCN-2025-8812 | Page 4 / 21</div></div></div>
        <div class="box">La Cámara de Comercio de Barcelona certifie que les marchandises décrites dans la facture FAC-ES-2025-4102 (185 pièces, 4,280 kg brut) sont originaires d'<b>Espagne (Union Européenne)</b>.</div>
        """]
        for lot in range(1, 18):
            pages.append(f"""<div class="page-break"></div>
            <div class="header"><div><div class="brand">ANNEXE QUALITÉ — LOT L-{lot:02d}</div></div><div style="text-align:right"><div class="sub">Ref: EXP-EU-2025-904 | Page {lot + 4} / 21</div></div></div>
            <table><thead><tr><th>Contrôle</th><th>Spécification</th><th>Mesure Lot L-{lot:02d}</th><th>Verdict</th></tr></thead><tbody>
              <tr><td>Dureté superficielle</td><td>58 – 62 HRC</td><td>{59.2 + (lot % 3) * 0.4:.1f} HRC</td><td>CONFORME</td></tr>
              <tr><td>Tolérance diamètre</td><td>&plusmn;0.015 mm</td><td>+0.00{(lot % 7) + 1} mm</td><td>CONFORME</td></tr>
              <tr><td>Contrôle magnétoscopique</td><td>0 fissure</td><td>0 défaut détecté</td><td>CONFORME</td></tr>
            </tbody></table>""")
        return _wrap_html("Dossier Export 21p", "".join(pages))

    raise KeyError(f"No synthetic template for {doc_id}")


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------

def source_all(root: Path) -> None:
    manifest_path = root / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Pre-fetch HuggingFace open dataset images once
    hf_cache: dict[str, tuple[bytes, str]] = {}
    for idx, doc_id in enumerate([
        "eb2_transactional_invoice_001",
        "eb2_transactional_invoice_002",
        "eb2_transactional_invoice_004",
        "eb2_transactional_invoice_005",
    ]):
        hf_cache[doc_id] = _fetch_hf_image("katanaml-org/invoices-donut-data-v1", "default", "test", idx)
    hf_cache["eb2_transactional_receipt_001"] = _fetch_hf_image("naver-clova-ix/cord-v2", "default", "test", 0)
    hf_cache["eb2_forms_generic_form_001"] = _fetch_hf_image("nielsr/funsd-layoutlmv3", "funsd", "test", 0)

    # Pre-fetch MIT OCW exam PDFs (2 real MIT exams)
    mit_pdfs = {
        "eb2_education_exam_coursework_002": (
            "https://ocw.mit.edu/courses/6-046j-design-and-analysis-of-algorithms-spring-2015/7f997947b08e35d735c3f8a5b58be836_MIT6_046JS15_final_exam.pdf",
            "CC BY-NC-SA 4.0 (MIT OCW)",
        ),
        "eb2_education_exam_coursework_003": (
            "https://ocw.mit.edu/courses/14-122-microeconomic-theory-spring-2015/e3b0c44298fc1c149afbf4c8996fb924_MIT14_122S15_final_exam.pdf",
            "CC BY-NC-SA 4.0 (MIT OCW)",
        ),
    }

    sec_ciks = {
        "eb2_financial_reports_financial_statement_001": ("0000320193", "Apple Inc. 10-Q"),
        "eb2_financial_reports_financial_statement_002": ("0000789019", "Microsoft Corp. 10-Q"),
        "eb2_financial_reports_financial_statement_003": ("0001045810", "NVIDIA Corp. 10-Q"),
    }

    updated: list[dict[str, Any]] = []
    for i, r in enumerate(rows):
        doc_id = r["doc_id"]
        mod = r["modality"]
        seed = 1000 + i * 17
        print(f"[{i+1:02d}/50] {doc_id} ({mod}, {r['page_band']}, {r['language']}) ...", flush=True)

        # 1. SEC EDGAR 10-Q HTML financial statements
        if doc_id in sec_ciks:
            cik, _ = sec_ciks[doc_id]
            out = root / f"{doc_id}.html"
            url = _fetch_sec_10q_html(cik, out)
            r.update(source_kind="public_open", source_url=url, license="US Public Domain (SEC EDGAR)", file_path=out.name, status="sourced")

        # 2. Federal Register HTML (govinfo)
        elif doc_id == "eb2_legal_regulatory_policy_001":
            url = "https://www.govinfo.gov/content/pkg/FR-2024-01-02/html/FR-2024-01-02.htm"
            text = _http_get(url).decode("utf-8", errors="replace")[:95_000] + "\n</pre></body></html>"
            out = root / f"{doc_id}.html"
            out.write_text(text, encoding="utf-8")
            r.update(source_kind="public_open", source_url=url, license="US Public Domain (govinfo)", file_path=out.name, status="sourced")

        # 3. FRED CSV tabular log
        elif doc_id == "eb2_tabular_spreadsheet_log_001":
            url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=UNRATE"
            lines = _http_get(url).decode("utf-8", errors="replace").splitlines()
            # Keep header + most recent 120 monthly rows (10 years = ~3 pages)
            trimmed = "\n".join([lines[0]] + lines[-120:]) + "\n"
            out = root / f"{doc_id}.csv"
            out.write_text(trimmed, encoding="utf-8")
            r.update(source_kind="public_open", source_url=url, license="Public Data (FRED / BLS)", file_path=out.name, status="sourced")

        # 4. IRS Form 1099-NEC (1p)
        elif doc_id == "eb2_tax_tax_form_001":
            url = "https://www.irs.gov/pub/irs-pdf/f1099nec.pdf"
            out = root / f"{doc_id}.pdf"
            _trim_pdf(_http_get(url), out, max_pages=1)
            r.update(source_kind="public_open", source_url=url, license="US Public Domain (IRS)", file_path=out.name, status="sourced")

        # 5. Texas Instruments NE555 datasheet (10p)
        elif doc_id == "eb2_technical_datasheet_spec_002":
            url = "https://www.ti.com/lit/ds/symlink/ne555.pdf"
            out = root / f"{doc_id}.pdf"
            _trim_pdf(_http_get(url), out, max_pages=10)
            r.update(source_kind="public_open", source_url=url, license="Public Manufacturer Datasheet (TI)", file_path=out.name, status="sourced")

        # 6. SEC Exhibit 10 contract (8p digital PDF)
        elif doc_id == "eb2_legal_contract_002":
            out = root / f"{doc_id}.pdf"
            url = _fetch_sec_exhibit10_pdf("0000320193", out, max_pages=8)
            r.update(source_kind="public_open", source_url=url, license="US Public Domain (SEC EDGAR)", file_path=out.name, status="sourced")

        # 7. Abstention docs (real arXiv page 1 paired with mismatched schemas)
        elif doc_id == "eb2_abstention_schema_doc_mismatch_001":
            url = "https://arxiv.org/pdf/1706.03762.pdf"
            out = root / f"{doc_id}.pdf"
            _trim_pdf(_http_get(url), out, max_pages=1)
            r.update(source_kind="public_open", source_url=url, license="arXiv Open Access", file_path=out.name, status="sourced")
        elif doc_id == "eb2_abstention_schema_doc_mismatch_002":
            url = "https://arxiv.org/pdf/2303.08774.pdf"
            out = root / f"{doc_id}.pdf"
            _trim_pdf(_http_get(url), out, max_pages=1)
            r.update(source_kind="public_open", source_url=url, license="arXiv Open Access", file_path=out.name, status="sourced")

        # 8. HuggingFace open datasets (real invoices, CORD receipt, FUNSD form)
        elif doc_id in hf_cache:
            img_bytes, src_desc = hf_cache[doc_id]
            if mod == "photo_image":
                out = root / f"{doc_id}.jpg"
                Image.open(io.BytesIO(img_bytes)).convert("RGB").save(out, format="JPEG", quality=90)
            else:
                out = root / f"{doc_id}.pdf"
                _image_bytes_to_pdf(img_bytes, out)
            r.update(source_kind="public_open", source_url=src_desc, license="Open Research Dataset (HF)", file_path=out.name, status="sourced")

        # 9. MIT OCW exams (fallback to clean synthetic exam if hash URL changes)
        elif doc_id in mit_pdfs:
            url, lic = mit_pdfs[doc_id]
            out = root / f"{doc_id}.pdf"
            try:
                raw = _http_get(url)
                assert raw[:4] == b"%PDF"
                with tempfile.TemporaryDirectory() as td:
                    tmp_pdf = Path(td) / "mit.pdf"
                    _trim_pdf(raw, tmp_pdf, max_pages=4)
                    if mod == "scanned_pdf":
                        _pdf_to_scanned_pdf(tmp_pdf, out, seed=seed)
                    else:
                        shutil.copy2(tmp_pdf, out)
                r.update(source_kind="public_open", source_url=url, license=lic, file_path=out.name, status="sourced")
            except Exception:
                # Clean fallback exam
                html_str = _wrap_html("University Exam", f"""
                <div class="header"><div><div class="brand">PACIFIC STATE UNIVERSITY — CS 301</div><div class="sub">Algorithms &amp; Complexity | Midterm Examination ({doc_id[-3:]})</div></div>
                <div style="text-align:right"><div class="title">Midterm Exam</div><div class="sub">Time Allowed: 75 Minutes | Total: 100 Points</div></div></div>
                <h3>Problem 1 (30 pts): Asymptotic Bounds</h3><p>Order the following functions by asymptotic growth rate: n log n, 2^(log2 n), n^1.5, n(log n)^2, 1.5^n.</p>
                <h3>Problem 2 (35 pts): Minimum Spanning Trees</h3><p>Prove the cut property for weighted undirected graphs with distinct edge weights. Trace Kruskal's algorithm on a 6-vertex graph.</p>
                <div class="page-break"></div>
                <h3>Problem 3 (35 pts): Dynamic Programming</h3><p>Design an O(n^2) DP algorithm for Longest Increasing Subsequence and show how binary search improves it to O(n log n).</p>
                """)
                with tempfile.TemporaryDirectory() as td:
                    tmp_pdf = Path(td) / "exam.pdf"
                    _html_to_pdf(html_str, tmp_pdf)
                    if mod == "scanned_pdf":
                        _pdf_to_scanned_pdf(tmp_pdf, out, seed=seed)
                    else:
                        shutil.copy2(tmp_pdf, out)
                r.update(source_kind="synthetic_clean", source_url="synthetic://eb2_phase1a", license="CC0-1.0 (Synthetic)", file_path=out.name, status="sourced")

        # 10. Clean synthetic HTML->PDF / scanned_pdf / photo_image
        else:
            html_str = _synth_html(doc_id)
            with tempfile.TemporaryDirectory() as td:
                raw_pdf = Path(td) / "raw.pdf"
                _html_to_pdf(html_str, raw_pdf)
                if mod == "photo_image":
                    out = root / f"{doc_id}.jpg"
                    _pdf_first_page_to_photo(raw_pdf, out, seed=seed)
                elif mod == "scanned_pdf":
                    out = root / f"{doc_id}.pdf"
                    _pdf_to_scanned_pdf(raw_pdf, out, seed=seed)
                else:
                    out = root / f"{doc_id}.pdf"
                    shutil.copy2(raw_pdf, out)
            r.update(source_kind="synthetic_clean", source_url="synthetic://eb2_phase1a", license="CC0-1.0 (Synthetic)", file_path=out.name, status="sourced")

        updated.append(r)

    manifest_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in updated) + "\n", encoding="utf-8")
    pub = sum(1 for r in updated if r["source_kind"] == "public_open")
    syn = sum(1 for r in updated if r["source_kind"] == "synthetic_clean")
    print(f"\nDone! Sourced {len(updated)} documents ({pub} public_open, {syn} synthetic_clean) into {root}")


def restyle_synthetic_only(root: Path) -> None:
    """Re-render ONLY synthetic_clean docs with diverse visual themes (keeps public docs & .test.json untouched)."""
    global _ACTIVE_THEME
    manifest_path = root / "manifest.jsonl"
    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    count = 0
    for i, r in enumerate(rows):
        if r.get("source_kind") != "synthetic_clean":
            continue
        doc_id = r["doc_id"]
        mod = r["modality"]
        seed = 1000 + i * 17
        theme = _DOC_THEME_MAP.get(doc_id, "modern_saas_teal")
        _ACTIVE_THEME = theme
        print(f"[restyle] {doc_id} ({mod}) -> theme={theme}", flush=True)
        try:
            html_str = _synth_html(doc_id)
        except KeyError:
            # Fallback MIT exam synthetic
            html_str = _wrap_html("University Exam", f"""
            <div class="header"><div><div class="brand">PACIFIC STATE UNIVERSITY — CS 301</div><div class="sub">Algorithms &amp; Complexity | Midterm Examination ({doc_id[-3:]})</div></div>
            <div style="text-align:right"><div class="title">Midterm Exam</div><div class="sub">Time Allowed: 75 Minutes | Total: 100 Points</div></div></div>
            <h3>Problem 1 (30 pts): Asymptotic Bounds</h3><p>Order the following functions by asymptotic growth rate: n log n, 2^(log2 n), n^1.5, n(log n)^2, 1.5^n.</p>
            <h3>Problem 2 (35 pts): Minimum Spanning Trees</h3><p>Prove the cut property for weighted undirected graphs with distinct edge weights. Trace Kruskal's algorithm on a 6-vertex graph.</p>
            <div class="page-break"></div>
            <h3>Problem 3 (35 pts): Dynamic Programming</h3><p>Design an O(n^2) DP algorithm for Longest Increasing Subsequence and show how binary search improves it to O(n log n).</p>
            """)
        with tempfile.TemporaryDirectory() as td:
            raw_pdf = Path(td) / "raw.pdf"
            _html_to_pdf(html_str, raw_pdf)
            if mod == "photo_image":
                out = root / f"{doc_id}.jpg"
                _pdf_first_page_to_photo(raw_pdf, out, seed=seed)
            elif mod == "scanned_pdf":
                out = root / f"{doc_id}.pdf"
                _pdf_to_scanned_pdf(raw_pdf, out, seed=seed)
            else:
                out = root / f"{doc_id}.pdf"
                shutil.copy2(raw_pdf, out)
        count += 1
    print(f"\nRestyled {count} synthetic documents across {len(set(_DOC_THEME_MAP.values()))} distinct visual themes.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="Pilot directory containing manifest.jsonl")
    ap.add_argument("--restyle-synthetic-only", action="store_true", help="Re-render only synthetic_clean docs with diverse themes")
    a = ap.parse_args()
    if a.restyle_synthetic_only:
        restyle_synthetic_only(Path(a.dir).resolve())
    else:
        source_all(Path(a.dir).resolve())


if __name__ == "__main__":
    main()
