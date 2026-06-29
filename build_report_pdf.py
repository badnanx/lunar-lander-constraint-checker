"""Render report.md to report.pdf (hand-in copy), figures included.

Dev tool (markdown + xhtml2pdf, pure pip); not needed to run the checker. Run:
    python build_report_pdf.py
"""
import os

import markdown
from xhtml2pdf import pisa

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "report.md")
OUT = os.path.join(HERE, "report.pdf")

CSS = """
@page { size: letter; margin: 1.5cm 1.8cm; }
body { font-family: Helvetica; font-size: 10pt; color: #1a1a1a; line-height: 1.4; }
h1 { font-size: 17pt; }
h2 { font-size: 13pt; margin-top: 14pt; }
table { border-collapse: collapse; margin: 8pt 0; }
th, td { border: 0.5pt solid #999; padding: 3pt 6pt; font-size: 8.5pt; }
th { background: #f0f0f0; }
img { width: 16.5cm; }
code { font-family: Courier; font-size: 8.5pt; background: #f2f2f2; }
pre { background: #f6f6f6; padding: 6pt; font-size: 8.5pt; }
"""

SUBST = {"−": "-", "≥": ">=", "≡": "=="}   # glyphs the default reportlab font cannot draw


def link_callback(uri, rel):
    path = uri if os.path.isabs(uri) else os.path.join(HERE, uri)
    return path if os.path.exists(path) else uri


def main():
    with open(SRC, encoding="utf-8") as f:
        text = f.read()
    for bad, good in SUBST.items():
        text = text.replace(bad, good)
    body = markdown.markdown(text, extensions=["tables", "fenced_code"])
    html = f"<html><head><style>{CSS}</style></head><body>{body}</body></html>"
    with open(OUT, "wb") as out:
        result = pisa.CreatePDF(html, dest=out, link_callback=link_callback)
    print("ERROR rendering PDF" if result.err else f"wrote {OUT}  ({os.path.getsize(OUT) // 1024} KB)")


if __name__ == "__main__":
    main()
