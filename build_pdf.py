#!/usr/bin/env python3
"""Render B_Cell_IFNAR1_Lupus_IgAN_Atlas_Preprint.md to PDF (using WeasyPrint if installed,
or headless Chrome/Chromium fallback) and export every page to .cache/pdf_pages/page_*.png at 150 DPI
with automated per-page blank-space and balance diagnostics.
"""

from __future__ import annotations

import base64
import re
import shutil
import subprocess
from pathlib import Path

import markdown
import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parent
MD_PATH = ROOT / "B_Cell_IFNAR1_Lupus_IgAN_Atlas_Preprint.md"
HTML_PATH = ROOT / ".cache" / "preprint_render.html"
PDF_PATH = ROOT / "B_Cell_IFNAR1_Lupus_IgAN_Atlas_Preprint.pdf"
PAGES_DIR = ROOT / ".cache" / "pdf_pages"

ACADEMIC_CSS = """
@page {
  size: letter;
  margin: 0.48in 0.52in 0.49in 0.52in;
  @top-left {
    content: "BAFF/APRIL/CD20, IFNAR1, and Calcineurin Blockade in Lupus and IgAN";
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 7.2pt;
    color: #64748b;
  }
  @top-right {
    content: "Bailey (2026) | Preprint";
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 7.2pt;
    color: #64748b;
  }
  @bottom-center {
    content: counter(page);
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 8.2pt;
    color: #555;
  }
}
@page :first { @top-left { content: none; } @top-right { content: none; } }
body {
  font-family: "Times New Roman", Times, Georgia, serif;
  font-variant-numeric: lining-nums;
  font-feature-settings: "lnum" 1;
  font-size: 9.4pt;
  line-height: 1.27;
  color: #1a1a1a;
  margin: 0;
}
h1, h2, h3, h4 {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  color: #111827;
  page-break-after: avoid;
  font-variant-numeric: lining-nums;
}
h1 { font-size: 13.0pt; line-height: 1.22; margin: 0 0 5px 0; border-bottom: 1.5px solid #1e3a5f; padding-bottom: 4px; }
h2 { font-size: 10.3pt; color: #1e3a5f; margin: 8px 0 3px 0; border-bottom: 0.6px solid #cbd5e1; }
h3 { font-size: 9.2pt; margin: 6px 0 2.5px 0; }
p { margin: 0 0 4.2px 0; orphans: 3; widows: 3; }
sup, sub { line-height: 0; font-size: 72%; }
ul, ol { margin: 2.5px 0 5px 0; padding-left: 18px; }
li { margin-bottom: 1.5px; }
blockquote { margin: 5.5px 0 7px 0; padding: 5.5px 9.5px; background: #f8fafc; border-left: 3px solid #1e3a5f; font-size: 8.45pt; }
blockquote ul { margin: 2.5px 0 1px 0; padding-left: 15px; }
hr { border: none; border-top: 0.5px solid #e2e8f0; margin: 5px 0; }
code, pre, a { hyphens: none; -webkit-hyphens: none; }
code { font-family: "SFMono-Regular", Menlo, Consolas, monospace; font-size: 7.5pt; background: #f3f4f6; padding: 0 2px; font-variant-numeric: lining-nums; }
a { color: #1d4ed8; text-decoration: none; overflow-wrap: anywhere; }
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 7.1pt;
  line-height: 1.18;
  margin: 3px 0 5.5px 0;
  page-break-inside: avoid;
  font-variant-numeric: lining-nums;
  font-feature-settings: "lnum" 1;
}
thead { display: table-header-group; }
tr { page-break-inside: avoid; }
table.splittable { page-break-inside: auto; }
th, td { border: 1px solid #cbd5e1; padding: 1.8px 3.0px; vertical-align: top; text-align: left; }
th { background: #eff4f9; font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif; font-weight: 600; }
table code { font-size: 6.4pt; white-space: nowrap; }
.nowrap { white-space: nowrap; }
.table-caption { page-break-after: avoid; margin: 6.5px 0 2px 0; font-size: 8.1pt; }
.fig-block { page-break-inside: avoid; margin: 5px 0 6.5px 0; text-align: center; }
img { max-width: 100%; max-height: 4.58in; width: auto; height: auto; display: block; margin: 2px auto; }
.fig-caption { font-size: 7.85pt; line-height: 1.25; color: #334155; text-align: left; margin: 2.5px 0 5.5px 0; }
.keep-section { page-break-inside: avoid; }
.keep-section ul { font-size: 8.0pt; line-height: 1.20; margin: 2px 0 3.5px 0; }
.keep-section code { font-size: 7.1pt; }
ol.references {
  font-size: 7.3pt;
  line-height: 1.12;
  padding-left: 19px;
  font-variant-numeric: lining-nums;
  font-feature-settings: "lnum" 1;
}
ol.references li { page-break-inside: avoid; margin-bottom: 0.6px; }
"""


def find_chrome() -> str:
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
        shutil.which("chromium-browser") or "",
    ]
    for cand in candidates:
        if cand and Path(cand).exists():
            return cand
    raise RuntimeError("Neither WeasyPrint nor Chrome/Chromium was found.")


def embed_local_images(html: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        src = match.group(1)
        if src.startswith(("http://", "https://", "data:")):
            return match.group(0)
        img = (ROOT / src).resolve()
        if not img.exists():
            raise FileNotFoundError(f"Missing figure {src}")
        b64 = base64.b64encode(img.read_bytes()).decode("ascii")
        return f'src="data:image/png;base64,{b64}"'

    return re.sub(r'src="([^"]+\.png)"', _repl, html)


def _wrap_text_nodes(html: str, pattern: str) -> str:
    parts = re.split(r"(<[^>]+>)", html)
    depth = 0
    rx = re.compile(pattern)
    for i, seg in enumerate(parts):
        if seg.startswith("<"):
            low = seg.lower()
            if low.startswith("<a ") or low.startswith("<a>") or low.startswith("<code"):
                depth += 1
            elif low in {"</a>", "</code>"} and depth:
                depth -= 1
            continue
        if depth == 0 and seg:
            parts[i] = rx.sub(r'<span class="nowrap">\g<0></span>', seg)
    return "".join(parts)


def postprocess_html(html: str) -> str:
    html = re.sub(
        r"(<h2[^>]*>Data (?:&amp;|and) Code Availability</h2>\s*<p>.*?</p>\s*<ul>.*?</ul>)",
        r'<div class="keep-section">\1</div>',
        html,
        flags=re.S,
    )
    ref = re.search(r"(<h2[^>]*>.*?References.*?</h2>\s*)<ol>", html, flags=re.I | re.S)
    if ref:
        html = html[: ref.start()] + ref.group(1) + '<ol class="references">' + html[ref.end() :]
    html = re.sub(
        r"<p>(<img[^>]+>)</p>\s*<p>(<strong>Figure \d+[\.:].*?)</p>",
        r'<div class="fig-block">\1<p class="fig-caption">\2</p></div>',
        html,
        flags=re.S,
    )
    html = re.sub(r"<p>(<strong>Table \d+[\.:].*?)</p>(\s*<table>)", r'<p class="table-caption">\1</p>\2', html, flags=re.S)
    # Very tall tables (>= 14 body rows) may flow across a page break (header row repeats) instead of leaving a half-blank page
    html = re.sub(
        r"<table>(.*?)</table>",
        lambda m: ('<table class="splittable">' if m.group(1).count('<tr>') - 1 >= 14 else '<table>') + m.group(1) + '</table>',
        html,
        flags=re.S,
    )
    html = re.sub(r"(?:\d+(?:\.\d+)?\s*×\s*|[<>≤≥]\s*)?10<sup>[^<]+</sup>", r'<span class="nowrap">\g<0></span>', html)
    html = re.sub(r"<em>[pq]</em>\s*[=<>≤≥]\s*(?:<span class=\"nowrap\">[^<]+(?:<sup>[^<]+</sup>)?</span>|[^\s<),;]+)", r'<span class="nowrap">\g<0></span>', html)
    html = _wrap_text_nodes(html, r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+")
    html = _wrap_text_nodes(html, r"PMID:\s?\d+")
    html = _wrap_text_nodes(html, r"\b\d{4}-\d{2}-\d{2}\b")
    html = _wrap_text_nodes(html, r"\bX-ray\b")
    html = _wrap_text_nodes(html, r"\([^()\n]{0,42}\d+(?:\.\d+)?\s*[–−-]\s*(?:\d+(?:\.\d+)?|∞)[^()\n]{0,12}\)")
    html = _wrap_text_nodes(html, r"(?:[<>≤≥±+−-]\s*)?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*[–−-]\s*\d+(?:,\d{3})*(?:\.\d+)?)?\s*Å²?")
    return html


def build_pdf() -> int:
    md_text = MD_PATH.read_text(encoding="utf-8")
    m_h1 = re.search(r"^#\s+(.+)$", md_text, flags=re.M)
    doc_title = m_h1.group(1).strip() if m_h1 else "B-Cell Survival (BAFF/APRIL/CD20), Type I Interferon (IFNAR1), and Calcineurin Blockade in Lupus and IgA Nephropathy"
    body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "sane_lists"],
        output_format="html5",
    )
    body = postprocess_html(embed_local_images(body))
    html = (
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{doc_title}</title>"
        f"<meta name='author' content='Jacob M. Bailey'>"
        f"<meta name='subject' content='Multi-modal translational atlas of BAFF/APRIL/CD20, IFNAR1, and calcineurin blockade in SLE, LN, and IgAN'>"
        f"<style>{ACADEMIC_CSS}</style></head><body>{body}</body></html>"
    )
    HTML_PATH.parent.mkdir(parents=True, exist_ok=True)
    HTML_PATH.write_text(html, encoding="utf-8")

    # Prefer WeasyPrint when installed, else headless Google Chrome/Chromium
    rendered = False
    try:
        import weasyprint  # type: ignore[import-not-found]
        weasyprint.HTML(string=html, base_url=str(ROOT)).write_pdf(str(PDF_PATH))
        rendered = True
        engine = "weasyprint"
    except Exception:
        chrome = find_chrome()
        res = subprocess.run(
            [
                chrome,
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--use-mock-keychain",
                "--no-pdf-header-footer",
                f"--print-to-pdf={PDF_PATH}",
                HTML_PATH.as_uri(),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0 or not PDF_PATH.exists():
            raise RuntimeError(res.stderr[-500:])
        rendered = True
        engine = "headless-chrome"

    assert rendered
    # Stamp explicit PDF document metadata (author, title, subject, keywords) cleanly via PyMuPDF
    doc_meta = pymupdf.open(PDF_PATH)
    doc_meta.set_metadata({
        "title": doc_title,
        "author": "Jacob M. Bailey",
        "subject": "Multi-modal translational atlas of BAFF/APRIL/CD20, IFNAR1, and calcineurin blockade in SLE, LN, and IgAN",
        "keywords": "SLE, Lupus Nephritis, IgA Nephropathy, BAFF, APRIL, IFNAR1, Obinutuzumab, Voclosporin, Sibeprenlimab, FAERS, Structural Biology",
        "creator": "B-Cell-IFNAR1-Lupus-IgAN-Atlas build_pdf.py",
    })
    tmp_pdf = PDF_PATH.with_suffix(".tmp.pdf")
    doc_meta.save(str(tmp_pdf), deflate=True)
    doc_meta.close()
    tmp_pdf.replace(PDF_PATH)

    if PAGES_DIR.exists():
        for old in PAGES_DIR.glob("page_*.png"):
            old.unlink()
    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(PDF_PATH)
    blanks = []
    for i, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=150, alpha=False)
        out_png = PAGES_DIR / f"page_{i:02d}.png"
        pix.save(out_png)
        # Measure lower blank whitespace fraction of page (below last non-white row excluding page number)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        body_band = arr[int(pix.height * 0.06) : int(pix.height * 0.93), :, :]
        non_white_rows = np.where(np.any(body_band < 245, axis=(1, 2)))[0]
        if len(non_white_rows):
            used_frac = (non_white_rows[-1] + 1) / body_band.shape[0]
            blank_pct = round(max(0.0, (1.0 - used_frac) * 100.0), 1)
        else:
            blank_pct = 100.0
        blanks.append((i, blank_pct))
    n = doc.page_count
    doc.close()
    print(f"Built {PDF_PATH.name} via {engine}: {n} pages, {PDF_PATH.stat().st_size:,} bytes")
    print("Per-page bottom blank %:", ", ".join(f"p{p}:{b:.1f}%" for p, b in blanks))
    return n


if __name__ == "__main__":
    build_pdf()
