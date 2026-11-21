"""Build REPORT.pdf from REPORT.md (markdown -> styled HTML -> headless Chrome print).

Needs `pip install markdown` and Google Chrome. Images are resolved relative to the repo root.
Usage: python scripts/build_pdf.py
"""
import re
import subprocess
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
CSS = """
@page { size: Letter; margin: 0.7in 0.65in; }
body { font-family: Georgia, 'Times New Roman', serif; font-size: 10.2pt; line-height: 1.42; color: #111; }
h1 { font-size: 19pt; line-height: 1.2; margin: 0 0 6pt; }
h2 { font-size: 14pt; margin: 18pt 0 6pt; border-bottom: 1px solid #999; padding-bottom: 2pt; page-break-after: avoid; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; page-break-after: avoid; }
p, li { orphans: 3; widows: 3; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-family: Helvetica, Arial, sans-serif;
        font-size: 8.2pt; page-break-inside: avoid; }
th, td { border: 1px solid #bbb; padding: 3pt 5pt; vertical-align: top; text-align: left; }
th { background: #eef1f4; }
code { font-family: Menlo, monospace; font-size: 8.4pt; background: #f4f4f4; padding: 0 2pt; }
pre { background: #f6f6f6; padding: 6pt; font-size: 7.6pt; line-height: 1.25; overflow: hidden; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
img { max-width: 92%; display: block; margin: 6pt auto 10pt; page-break-inside: avoid; }
hr { border: 0; border-top: 1px solid #ccc; margin: 12pt 0; }
a { color: #1a4d8f; text-decoration: none; }
"""


def main():
    md = (ROOT / "REPORT.md").read_text()
    # the markdown library needs a blank line before a list or table that follows a paragraph
    md = re.sub(r"(?m)^(?!\s*(?:[-*] |\||\d+\. )|\s*$)(.+)\n(?=\s*(?:[-*] |\d+\. |\|))", r"\1\n\n", md)
    html = markdown.markdown(md, extensions=["tables", "fenced_code", "sane_lists"])
    doc = (f"<!doctype html><html><head><meta charset='utf-8'><base href='{ROOT.as_uri()}/'>"
           f"<title>Appealio report</title><style>{CSS}</style></head><body>{html}</body></html>")
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "report.html"
        src.write_text(doc)
        out = ROOT / "REPORT.pdf"
        subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        "--allow-file-access-from-files", f"--print-to-pdf={out}", src.as_uri()],
                       check=True, capture_output=True, timeout=180)
    print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
