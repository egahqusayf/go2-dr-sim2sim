"""Fase 4: LAPORAN_Project07.md -> HTML -> PDF (Chrome headless). GIF diganti filmstrip-nya di PDF.

    .venv-mujoco/bin/python scripts/build_report_pdf.py
"""

import re
import shutil
import subprocess
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "report" / "LAPORAN_Project07.md"
CSS = """
@page { size: A4; margin: 16mm 15mm 18mm 15mm; }
body { font-family: 'DejaVu Sans', sans-serif; font-size: 9.6pt; line-height: 1.42; color: #191919; }
h1 { font-size: 17pt; margin: 0 0 4pt 0; } h2 { font-size: 12.5pt; margin: 14pt 0 4pt; border-bottom: 1px solid #e7e7e7; }
h3 { font-size: 10.8pt; margin: 10pt 0 3pt; }
table { border-collapse: collapse; margin: 6pt 0; font-size: 8.4pt; width: 100%; page-break-inside: avoid; }
th, td { border: 1px solid #d0d0d0; padding: 2.5pt 4pt; vertical-align: top; } th { background: #f4f4f4; }
img { max-width: 100%; display: block; margin: 6pt auto 2pt; page-break-inside: avoid; }
blockquote { margin: 6pt 0; padding: 4pt 9pt; background: #f4f8fe; border-left: 3px solid #257de0; }
em { color: #444; } code { font-size: 8.5pt; background: #f4f4f4; padding: 0 2pt; }
"""


LIST = re.compile(r"^(>\s?)?(\s*)([-*]|\d+\.)\s")


def normalize(text):
    """Python-Markdown: baris kosong sebelum daftar & indentasi bertingkat 4 spasi (GitHub cukup 2)."""
    out, prev = [], ""
    for line in text.splitlines():
        q = ">" if line.startswith(">") else ""
        body = line[1:].lstrip(" ") if q else line
        ind = len(body) - len(body.lstrip(" "))
        if ind and not body.lstrip().startswith("|"):
            body = " " * (ind * 2) + body.lstrip(" ")
        is_item = bool(LIST.match(body))
        prev_body = prev[1:].strip() if prev.startswith(">") else prev.strip()
        if is_item and prev_body and not LIST.match(prev[1:].lstrip(" ") if prev.startswith(">") else prev) \
                and not prev_body.startswith(("-", "*")) and ind == 0:
            out.append(q)
        new = (q + " " + body) if q else body
        out.append(new)
        prev = new
    return "\n".join(out)


def main():
    text = normalize(MD.read_text())
    text = re.sub(r"\(([^)]*?)\.gif\)", r"(\1_filmstrip.png)", text)  # PDF: gambar statis
    body = markdown.markdown(text, extensions=["tables"])
    html = MD.with_suffix(".html")
    html.write_text(f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head><body>{body}</body></html>")
    pdf = MD.with_suffix(".pdf")
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    html.as_uri()], check=True, capture_output=True)
    html.unlink()
    print("PDF", pdf, f"{pdf.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
