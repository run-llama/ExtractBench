"""Local human-validation web app for ExtractBench-2 `.test.json` annotations.

Displays the source PDF/image/text on the left and an interactive JSON editor for
``expected_output``, ``_field_rules``, ``data_schema``, and ``metadata`` on the right,
with live JSON + JSON Schema validation and one-click ``Save & Mark Verified``.

Usage:
    uv run --directory ~/ExtractBench --with pymupdf --with jsonschema \\
        python scripts/eb2_phase1/review_app.py --dir ./eb2_phase1a --port 8765
"""

from __future__ import annotations

import argparse
import csv
import html
import io
import json
import mimetypes
import os
import re
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
TEXT_EXTS = {".txt", ".md", ".html", ".htm", ".csv", ".tsv", ".xml"}


def _discover_cases(root: Path) -> list[dict[str, Any]]:
    """Find all ``*.test.json`` files under ``root`` (sorted by relative path)."""
    cases: list[dict[str, Any]] = []
    for p in sorted(root.rglob("*.test.json")):
        rel = p.relative_to(root).as_posix()
        stem = p.name.removesuffix(".test.json")
        # Find sibling source document
        source: Path | None = None
        for cand in sorted(p.parent.glob(f"{stem}.*")):
            if cand.is_file() and not cand.name.endswith(".json"):
                source = cand
                break
        verified = False
        l1 = ""
        l2 = ""
        lang = ""
        modality = ""
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            meta = obj.get("metadata") or {}
            verified = bool(meta.get("human_verified", False))
            l1 = str(meta.get("l1", ""))
            l2 = str(meta.get("l2", ""))
            lang = str(meta.get("language", ""))
            modality = str(meta.get("modality", ""))
        except Exception:
            pass
        cases.append(
            {
                "id": rel,
                "stem": stem,
                "path": p,
                "source": source,
                "verified": verified,
                "l1": l1,
                "l2": l2,
                "language": lang,
                "modality": modality,
            }
        )
    return cases


def _page_count_for_source(source: Path | None) -> tuple[int, str]:
    """Return ``(page_count, kind)`` where kind is pdf|image|text|none."""
    if source is None or not source.exists():
        return 0, "none"
    ext = source.suffix.lower()
    if ext == ".pdf":
        import fitz  # pymupdf

        with fitz.open(source) as doc:
            return len(doc), "pdf"
    if ext in IMAGE_EXTS:
        return 1, "image"
    if ext in TEXT_EXTS:
        return 1, "text"
    return 0, "none"


def _render_page_bytes(source: Path, page_idx: int, dpi: int = 150) -> tuple[bytes, str]:
    """Return ``(payload_bytes, content_type)`` for the given 0-indexed page."""
    ext = source.suffix.lower()
    if ext == ".pdf":
        import fitz  # pymupdf

        with fitz.open(source) as doc:
            if page_idx < 0 or page_idx >= len(doc):
                raise IndexError(f"page {page_idx} out of range (0..{len(doc) - 1})")
            pix = doc[page_idx].get_pixmap(dpi=max(72, min(dpi, 300)))
            return pix.tobytes("png"), "image/png"
    if ext in IMAGE_EXTS:
        mime = mimetypes.guess_type(source.name)[0] or "application/octet-stream"
        return source.read_bytes(), mime
    if ext in {".html", ".htm"}:
        raw_html = source.read_text(encoding="utf-8", errors="replace")
        # Strip XML prolog and <script> tags so XHTML/iXBRL filings render cleanly as HTML5
        cleaned = re.sub(r"^\s*<\?xml[^>]*\?>\s*", "", raw_html)
        cleaned = re.sub(r"<script\b[^>]*>.*?</script>", "", cleaned, flags=re.IGNORECASE | re.DOTALL)
        inject = "<style>html,body{background:#ffffff;color:#111827;padding:12px 18px;font-family:system-ui,-apple-system,sans-serif;}</style>"
        if re.search(r"</head>", cleaned, flags=re.IGNORECASE):
            cleaned = re.sub(r"</head>", inject + "</head>", cleaned, count=1, flags=re.IGNORECASE)
        else:
            cleaned = "<!doctype html><meta charset=utf-8>" + inject + cleaned
        return cleaned.encode("utf-8"), "text/html; charset=utf-8"
    if ext in {".csv", ".tsv"}:
        text = source.read_text(encoding="utf-8", errors="replace")
        delim = "\t" if ext == ".tsv" else ","
        rows = list(csv.reader(io.StringIO(text), delimiter=delim))
        trs = []
        for idx_r, row in enumerate(rows):
            tag = "th" if idx_r == 0 else "td"
            cells = "".join(f"<{tag}>{html.escape(c)}</{tag}>" for c in row)
            trs.append(f"<tr>{cells}</tr>")
        body = (
            "<!doctype html><meta charset=utf-8>"
            "<style>body{background:#0d1117;color:#e6edf3;font:12.5px/1.4 ui-monospace,monospace;padding:12px;margin:0;}"
            "table{border-collapse:collapse;width:100%;}th,td{border:1px solid #30363d;padding:5px 8px;text-align:left;}"
            "th{background:#161b22;position:sticky;top:0;}</style>"
            f"<body><table>{''.join(trs)}</table></body>"
        )
        return body.encode("utf-8"), "text/html; charset=utf-8"
    if ext in TEXT_EXTS:
        text = source.read_text(encoding="utf-8", errors="replace")
        body = (
            "<!doctype html><meta charset=utf-8>"
            "<style>body{background:#11161d;color:#e6edf3;font:13px/1.5 ui-monospace,monospace;"
            "padding:16px;white-space:pre-wrap;margin:0;}</style>"
            f"<body>{html.escape(text)}</body>"
        )
        return body.encode("utf-8"), "text/html; charset=utf-8"
    raise ValueError(f"Unsupported source extension: {ext}")


def _validate_against_schema(expected_output: Any, data_schema: Any) -> list[str]:
    """Validate ``expected_output`` against ``data_schema`` using jsonschema if available."""
    if not isinstance(data_schema, dict) or not data_schema:
        return []
    try:
        import jsonschema
    except ImportError:
        return []
    errors: list[str] = []
    try:
        validator_cls = jsonschema.validators.validator_for(data_schema)
        validator = validator_cls(data_schema)
        for err in sorted(validator.iter_errors(expected_output), key=lambda e: list(e.path)):
            loc = ".".join(str(p) for p in err.path) or "<root>"
            errors.append(f"{loc}: {err.message}")
            if len(errors) >= 25:
                errors.append("... (truncated after 25 errors)")
                break
    except Exception as exc:
        errors.append(f"<schema error>: {exc}")
    return errors


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>ExtractBench-2 Human Review</title>
<style>
  :root {
    --bg: #0d1117; --panel: #161b22; --border: #30363d; --text: #e6edf3;
    --muted: #8b949e; --accent: #58a6ff; --green: #3fb950; --red: #f85149; --yellow: #d29922;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text); font: 13px/1.4 -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; height: 100vh; display: flex; flex-direction: column; overflow: hidden; }
  header { display: flex; align-items: center; gap: 8px; padding: 8px 12px; background: var(--panel); border-bottom: 1px solid var(--border); flex-wrap: wrap; }
  header strong { font-size: 14px; margin-right: 4px; }
  select, button, input { background: #21262d; color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 5px 9px; font-size: 12px; }
  button { cursor: pointer; }
  button:hover { border-color: var(--accent); }
  button.primary { background: #238636; border-color: #2ea043; color: #fff; font-weight: 600; }
  button.primary:hover { background: #2ea043; }
  button.warn { background: #3b2e13; border-color: var(--yellow); color: #f0c96a; }
  .pill { font-size: 11px; padding: 2px 8px; border-radius: 999px; border: 1px solid var(--border); color: var(--muted); }
  .pill.ok { border-color: var(--green); color: var(--green); }
  .pill.bad { border-color: var(--red); color: var(--red); }
  .spacer { flex: 1; }
  main { flex: 1; display: grid; grid-template-columns: 1fr 1fr; min-height: 0; }
  .pane { display: flex; flex-direction: column; min-height: 0; border-right: 1px solid var(--border); }
  .pane:last-child { border-right: none; }
  .toolbar { display: flex; align-items: center; gap: 6px; padding: 6px 10px; background: var(--panel); border-bottom: 1px solid var(--border); flex-wrap: wrap; }
  .viewer { flex: 1; overflow: auto; display: flex; justify-content: center; align-items: flex-start; padding: 12px; background: #090c10; }
  .viewer img { max-width: 100%; height: auto; box-shadow: 0 2px 16px rgba(0,0,0,0.6); transform-origin: top center; }
  .viewer iframe { width: 100%; height: 100%; border: none; background: #11161d; }
  .tabs { display: flex; gap: 4px; }
  .tab { padding: 5px 10px; border-radius: 6px; border: 1px solid transparent; background: transparent; color: var(--muted); }
  .tab.active { background: #21262d; border-color: var(--border); color: var(--text); font-weight: 600; }
  .editor-wrap { flex: 1; display: flex; flex-direction: column; min-height: 0; position: relative; }
  textarea.code { flex: 1; width: 100%; resize: none; background: #0d1117; color: #e6edf3; border: none; outline: none; padding: 12px; font: 12.5px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace; tab-size: 2; }
  .rule-bar { display: none; gap: 6px; padding: 6px 10px; background: #12171e; border-bottom: 1px solid var(--border); flex-wrap: wrap; align-items: center; }
  .rule-bar.show { display: flex; }
  .errors { max-height: 120px; overflow: auto; background: #261216; border-top: 1px solid #5c2229; color: #ffa198; padding: 6px 10px; font: 11.5px/1.4 ui-monospace, monospace; display: none; }
  .errors.show { display: block; }
  footer { display: flex; align-items: center; gap: 8px; padding: 8px 12px; background: var(--panel); border-top: 1px solid var(--border); }
  #toast { font-size: 12px; color: var(--muted); }
</style>
</head>
<body>
<header>
  <strong>ExtractBench-2 Review</strong>
  <select id="filterSel">
    <option value="all">All cases</option>
    <option value="unverified">Unverified only</option>
    <option value="verified">Verified only</option>
  </select>
  <button id="prevCaseBtn" title="Previous case">&larr;</button>
  <select id="caseSel" style="min-width:260px;max-width:420px;"></select>
  <button id="nextCaseBtn" title="Next case">&rarr;</button>
  <span id="verifiedBadge" class="pill">Unverified</span>
  <span id="metaBadge" class="pill"></span>
  <span class="spacer"></span>
  <span id="progressPill" class="pill">0 / 0 verified</span>
</header>

<main>
  <section class="pane">
    <div class="toolbar">
      <button id="prevPageBtn" title="Previous page ([)">&lsaquo; Page</button>
      <span id="pageLabel" class="pill">0 / 0</span>
      <button id="nextPageBtn" title="Next page (])">Page &rsaquo;</button>
      <span class="spacer"></span>
      <button id="zoomOutBtn">-</button>
      <button id="zoomFitBtn">Fit</button>
      <button id="zoomInBtn">+</button>
      <span id="sourceLabel" class="pill"></span>
    </div>
    <div class="viewer" id="viewer"></div>
  </section>

  <section class="pane">
    <div class="toolbar">
      <div class="tabs">
        <button class="tab active" data-tab="expected_output">expected_output</button>
        <button class="tab" data-tab="_field_rules">_field_rules</button>
        <button class="tab" data-tab="data_schema">data_schema</button>
        <button class="tab" data-tab="metadata">metadata &amp; tags</button>
      </div>
      <span class="spacer"></span>
      <button id="formatBtn" title="Pretty-print JSON">Format</button>
      <span id="jsonStatus" class="pill ok">JSON OK</span>
    </div>
    <div class="rule-bar" id="ruleBar">
      <input id="ruleFieldInput" placeholder="field_path (e.g. vendor_name)" style="width:200px;">
      <button data-rule="accepted_values">+ accepted_values</button>
      <button data-rule="must_be_empty">+ null: must_be_empty</button>
      <button data-rule="not_applicable">+ null: not_applicable</button>
      <button data-rule="text_fuzzy">+ norm: text_fuzzy</button>
    </div>
    <div class="editor-wrap">
      <textarea id="editor" class="code" spellcheck="false"></textarea>
    </div>
    <div id="schemaErrors" class="errors"></div>
  </section>
</main>

<footer>
  <button id="saveDraftBtn" title="Cmd/Ctrl+S">Save Draft</button>
  <button id="saveVerifyBtn" class="primary">Save &amp; Mark Verified &#10003;</button>
  <button id="unverifyBtn" class="warn" style="display:none;">Mark Unverified</button>
  <span id="toast">Ready. Shortcuts: Cmd+S save, [ / ] page</span>
</footer>

<script>
let allCases = [];
let filteredCases = [];
let currentId = null;
let currentDoc = null;
let currentTab = "expected_output";
let pageCount = 0;
let pageIdx = 0;
let sourceKind = "none";
let zoomPct = 100;

const $ = id => document.getElementById(id);

function setToast(msg, isErr = false) {
  $("toast").textContent = msg;
  $("toast").style.color = isErr ? "var(--red)" : "var(--muted)";
}

function getTabPayload(tab) {
  if (!currentDoc) return {};
  if (tab === "metadata") {
    return { metadata: currentDoc.metadata || {}, tags: currentDoc.tags || [] };
  }
  return currentDoc[tab] !== undefined ? currentDoc[tab] : {};
}

function syncEditorToDoc() {
  if (!currentDoc) return true;
  try {
    const parsed = JSON.parse($("editor").value);
    if (currentTab === "metadata") {
      if (parsed && typeof parsed === "object") {
        currentDoc.metadata = parsed.metadata || {};
        if (parsed.tags !== undefined) currentDoc.tags = parsed.tags;
      }
    } else {
      currentDoc[currentTab] = parsed;
    }
    $("jsonStatus").textContent = "JSON OK";
    $("jsonStatus").className = "pill ok";
    return true;
  } catch (e) {
    $("jsonStatus").textContent = "Invalid JSON";
    $("jsonStatus").className = "pill bad";
    setToast("JSON parse error: " + e.message, true);
    return false;
  }
}

function renderEditor() {
  $("editor").value = JSON.stringify(getTabPayload(currentTab), null, 2);
  $("jsonStatus").textContent = "JSON OK";
  $("jsonStatus").className = "pill ok";
  $("ruleBar").classList.toggle("show", currentTab === "_field_rules");
}

function renderViewer() {
  const viewer = $("viewer");
  viewer.innerHTML = "";
  $("pageLabel").textContent = pageCount > 0 ? `${pageIdx + 1} / ${pageCount}` : "0 / 0";
  if (!currentId || pageCount === 0) {
    viewer.innerHTML = '<div style="color:var(--muted);margin-top:40px;">No source document found beside this .test.json</div>';
    return;
  }
  const url = `/api/page/${encodeURIComponent(currentId)}/${pageIdx}?dpi=150`;
  if (sourceKind === "text") {
    const iframe = document.createElement("iframe");
    iframe.src = url;
    viewer.appendChild(iframe);
  } else {
    const img = document.createElement("img");
    img.src = url;
    img.style.width = zoomPct === 100 ? "auto" : `${zoomPct}%`;
    viewer.appendChild(img);
  }
}

function updateBadges() {
  const verified = Boolean(currentDoc && currentDoc.metadata && currentDoc.metadata.human_verified);
  $("verifiedBadge").textContent = verified ? "Verified" : "Unverified";
  $("verifiedBadge").className = verified ? "pill ok" : "pill";
  $("unverifyBtn").style.display = verified ? "inline-block" : "none";
  const m = (currentDoc && currentDoc.metadata) || {};
  const parts = [m.l1, m.l2, m.language, m.modality].filter(Boolean);
  $("metaBadge").textContent = parts.join(" / ") || "no tags";
  const nVer = allCases.filter(c => c.verified).length;
  $("progressPill").textContent = `${nVer} / ${allCases.length} verified`;
}

function showSchemaErrors(errs) {
  const box = $("schemaErrors");
  if (!errs || errs.length === 0) {
    box.className = "errors";
    box.textContent = "";
    return;
  }
  box.className = "errors show";
  box.textContent = "Schema validation warnings:\n" + errs.join("\n");
}

async function loadCases(preserveId = null) {
  const res = await fetch("/api/cases");
  allCases = await res.json();
  applyFilter(preserveId);
}

function applyFilter(preserveId = null) {
  const f = $("filterSel").value;
  filteredCases = allCases.filter(c => f === "all" || (f === "verified" ? c.verified : !c.verified));
  const sel = $("caseSel");
  sel.innerHTML = "";
  for (const c of filteredCases) {
    const opt = document.createElement("option");
    opt.value = c.id;
    opt.textContent = `${c.verified ? "[v] " : "[ ] "}${c.id}`;
    sel.appendChild(opt);
  }
  if (filteredCases.length === 0) {
    currentId = null;
    currentDoc = null;
    $("editor").value = "";
    renderViewer();
    updateBadges();
    return;
  }
  const target = (preserveId && filteredCases.some(c => c.id === preserveId))
    ? preserveId
    : filteredCases[0].id;
  sel.value = target;
  loadCase(target);
}

async function loadCase(id) {
  currentId = id;
  const res = await fetch(`/api/case/${encodeURIComponent(id)}`);
  const data = await res.json();
  currentDoc = data.case;
  pageCount = data.page_count || 0;
  sourceKind = data.source_kind || "none";
  pageIdx = 0;
  zoomPct = 100;
  $("sourceLabel").textContent = data.source_name || "no source";
  renderViewer();
  renderEditor();
  updateBadges();
  showSchemaErrors(data.schema_errors || []);
  setToast(`Loaded ${id}`);
}

async function saveCase(markVerified = null) {
  if (!currentId || !syncEditorToDoc()) return;
  if (markVerified !== null) {
    currentDoc.metadata = currentDoc.metadata || {};
    currentDoc.metadata.human_verified = markVerified;
    if (currentTab === "metadata") renderEditor();
  }
  const res = await fetch(`/api/case/${encodeURIComponent(currentId)}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ case: currentDoc }),
  });
  const data = await res.json();
  if (!res.ok) {
    setToast("Save failed: " + (data.error || res.statusText), true);
    return;
  }
  showSchemaErrors(data.schema_errors || []);
  const item = allCases.find(c => c.id === currentId);
  if (item) item.verified = Boolean(currentDoc.metadata && currentDoc.metadata.human_verified);
  updateBadges();
  const opt = [...$("caseSel").options].find(o => o.value === currentId);
  if (opt && item) opt.textContent = `${item.verified ? "[v] " : "[ ] "}${item.id}`;
  const warnTxt = (data.schema_errors && data.schema_errors.length) ? ` (${data.schema_errors.length} schema warnings)` : "";
  setToast(`Saved ${currentId}${warnTxt}`);
}

// Event wiring
$("filterSel").onchange = () => applyFilter(currentId);
$("caseSel").onchange = () => loadCase($("caseSel").value);
$("prevCaseBtn").onclick = () => {
  const i = filteredCases.findIndex(c => c.id === currentId);
  if (i > 0) { $("caseSel").value = filteredCases[i - 1].id; loadCase(filteredCases[i - 1].id); }
};
$("nextCaseBtn").onclick = () => {
  const i = filteredCases.findIndex(c => c.id === currentId);
  if (i >= 0 && i + 1 < filteredCases.length) { $("caseSel").value = filteredCases[i + 1].id; loadCase(filteredCases[i + 1].id); }
};
$("prevPageBtn").onclick = () => { if (pageIdx > 0) { pageIdx--; renderViewer(); } };
$("nextPageBtn").onclick = () => { if (pageIdx + 1 < pageCount) { pageIdx++; renderViewer(); } };
$("zoomOutBtn").onclick = () => { zoomPct = Math.max(50, zoomPct - 20); renderViewer(); };
$("zoomInBtn").onclick = () => { zoomPct = Math.min(240, zoomPct + 20); renderViewer(); };
$("zoomFitBtn").onclick = () => { zoomPct = 100; renderViewer(); };

document.querySelectorAll(".tab").forEach(btn => {
  btn.onclick = () => {
    if (!syncEditorToDoc()) return;
    currentTab = btn.dataset.tab;
    document.querySelectorAll(".tab").forEach(b => b.classList.toggle("active", b === btn));
    renderEditor();
  };
});

$("formatBtn").onclick = () => { if (syncEditorToDoc()) renderEditor(); };
$("saveDraftBtn").onclick = () => saveCase(null);
$("saveVerifyBtn").onclick = () => saveCase(true);
$("unverifyBtn").onclick = () => saveCase(false);

$("editor").addEventListener("input", () => {
  try {
    JSON.parse($("editor").value);
    $("jsonStatus").textContent = "JSON OK";
    $("jsonStatus").className = "pill ok";
  } catch {
    $("jsonStatus").textContent = "Invalid JSON";
    $("jsonStatus").className = "pill bad";
  }
});

document.querySelectorAll("#ruleBar button[data-rule]").forEach(btn => {
  btn.onclick = () => {
    if (!syncEditorToDoc()) return;
    const field = $("ruleFieldInput").value.trim() || "field_name";
    currentDoc._field_rules = currentDoc._field_rules || {};
    const entry = currentDoc._field_rules[field] || {};
    const kind = btn.dataset.rule;
    if (kind === "accepted_values") entry.accepted_values = entry.accepted_values || ["alt_value_1"];
    if (kind === "must_be_empty") entry.null_semantics = "must_be_empty";
    if (kind === "not_applicable") entry.null_semantics = "not_applicable";
    if (kind === "text_fuzzy") {
      entry.normalizers = Array.from(new Set([...(entry.normalizers || []), "text_fuzzy"]));
    }
    currentDoc._field_rules[field] = entry;
    renderEditor();
    setToast(`Added ${kind} rule on "${field}"`);
  };
});

document.addEventListener("keydown", e => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "s") {
    e.preventDefault();
    saveCase(null);
  } else if (document.activeElement !== $("editor") && document.activeElement !== $("ruleFieldInput")) {
    if (e.key === "[" && pageIdx > 0) { pageIdx--; renderViewer(); }
    if (e.key === "]" && pageIdx + 1 < pageCount) { pageIdx++; renderViewer(); }
  }
});

loadCases();
</script>
</body>
</html>
"""


def _make_handler(root: Path) -> type[BaseHTTPRequestHandler]:
    class ReviewHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # keep terminal clean

        def _send_json(self, obj: Any, status: int = HTTPStatus.OK) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _resolve_case(self, case_id: str) -> dict[str, Any] | None:
            for c in _discover_cases(root):
                if c["id"] == case_id:
                    return c
            return None

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                raw = INDEX_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            if path == "/api/cases":
                cases = [
                    {k: v for k, v in c.items() if k not in {"path", "source"}}
                    | {"has_source": c["source"] is not None}
                    for c in _discover_cases(root)
                ]
                self._send_json(cases)
                return

            if path.startswith("/api/case/"):
                case_id = urllib.parse.unquote(path[len("/api/case/") :])
                c = self._resolve_case(case_id)
                if c is None:
                    self._send_json({"error": "case not found"}, HTTPStatus.NOT_FOUND)
                    return
                doc = json.loads(c["path"].read_text(encoding="utf-8"))
                page_count, source_kind = _page_count_for_source(c["source"])
                errs = _validate_against_schema(doc.get("expected_output"), doc.get("data_schema"))
                self._send_json(
                    {
                        "id": case_id,
                        "case": doc,
                        "page_count": page_count,
                        "source_kind": source_kind,
                        "source_name": c["source"].name if c["source"] else "",
                        "schema_errors": errs,
                    }
                )
                return

            if path.startswith("/api/page/"):
                rest = path[len("/api/page/") :]
                if "/" not in rest:
                    self._send_json({"error": "bad page url"}, HTTPStatus.BAD_REQUEST)
                    return
                raw_id, raw_idx = rest.rsplit("/", 1)
                case_id = urllib.parse.unquote(raw_id)
                c = self._resolve_case(case_id)
                if c is None or c["source"] is None:
                    self._send_json({"error": "source not found"}, HTTPStatus.NOT_FOUND)
                    return
                qs = urllib.parse.parse_qs(parsed.query)
                dpi = int(qs.get("dpi", ["150"])[0])
                try:
                    payload, mime = _render_page_bytes(c["source"], int(raw_idx), dpi=dpi)
                except Exception as exc:
                    self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if not parsed.path.startswith("/api/case/"):
                self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
                return
            case_id = urllib.parse.unquote(parsed.path[len("/api/case/") :])
            c = self._resolve_case(case_id)
            if c is None:
                self._send_json({"error": "case not found"}, HTTPStatus.NOT_FOUND)
                return
            length = int(self.headers.get("Content-Length", "0"))
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                doc = body["case"]
                if not isinstance(doc, dict):
                    raise ValueError("case payload must be a JSON object")
            except Exception as exc:
                self._send_json({"error": f"invalid request: {exc}"}, HTTPStatus.BAD_REQUEST)
                return

            errs = _validate_against_schema(doc.get("expected_output"), doc.get("data_schema"))
            target: Path = c["path"]
            tmp = target.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, target)
            self._send_json({"ok": True, "schema_errors": errs})

    return ReviewHandler


def main() -> None:
    ap = argparse.ArgumentParser(description="Local human-validation web app for ExtractBench-2")
    ap.add_argument("--dir", required=True, help="Directory containing *.test.json + source docs")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()

    root = Path(a.dir).resolve()
    if not root.exists():
        raise SystemExit(f"Directory does not exist: {root}")
    cases = _discover_cases(root)
    print(f"Serving {len(cases)} test cases from {root} at http://{a.host}:{a.port}", flush=True)
    server = ThreadingHTTPServer((a.host, a.port), _make_handler(root))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")


if __name__ == "__main__":
    main()
