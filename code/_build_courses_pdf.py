"""Build PDF versions of the T01-T07 course Markdown files in courses/.

Pipeline: Markdown -> HTML (stdlib converter below) -> PDF via headless
LibreOffice. Run:  python3 code/_build_courses_pdf.py
Prints one line per file and a final BUILD DONE marker.
"""
import html as html_mod
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COURSES = os.path.join(ROOT, "courses")
SCRATCH = os.environ.get("TMPDIR", "/tmp")

FILES = [
    "T01_synthese_algebre_lineaire",
    "T01_projet_calculs_de_bruit",
    "T02_synthese_geometrie_analytique",
    "T02_projet_embeddings_similarite",
    "T03_synthese_calcul_optimisation",
    "T03_projet_entrainement_reseaux",
    "T04_synthese_theorie_probabilites",
    "T04_projet_simulation_risques",
    "T05_synthese_modelisation_statistique",
    "T05_projet_droite_trois_regards",
    "T06_synthese_tests_et_inference",
    "T06_projet_ab_testing",
    "T07_synthese_applications_datascience",
    "T07_projet_pipeline_desequilibre",
]

CSS = """
@page { margin: 1.9cm 2.1cm; }
body { font-family: "Liberation Serif", "DejaVu Serif", serif; font-size: 10.5pt;
       color: #1a1a1a; line-height: 1.35; }
h1 { font-size: 15pt; color: #14304f; border-bottom: 2px solid #14304f;
     padding-bottom: 4pt; }
h2 { font-size: 12.5pt; color: #14304f; margin-top: 14pt; }
h3 { font-size: 11pt; color: #23527c; margin-top: 10pt; }
hr { border: none; border-top: 1px solid #b9c4cf; }
table { border-collapse: collapse; margin: 8pt 0; }
th, td { border: 1px solid #8a97a5; padding: 3pt 8pt; font-size: 9.5pt; }
th { background: #e8eef4; }
pre { background: #f4f6f8; border: 1px solid #d4dbe2; padding: 7pt;
      font-family: "Liberation Mono", "DejaVu Sans Mono", monospace;
      font-size: 8.6pt; white-space: pre-wrap; line-height: 1.25; }
code { font-family: "Liberation Mono", "DejaVu Sans Mono", monospace;
       font-size: 9pt; background: #eef1f4; }
ul, ol { margin: 4pt 0 4pt 6pt; padding-left: 14pt; }
li { margin: 2pt 0; }
strong { color: #14304f; }
"""


def inline_fmt(text):
    """Escape HTML, then apply code spans, bold and italic."""
    parts = re.split(r"`([^`]+)`", html_mod.escape(text))
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1:  # code span
            out.append(f"<code>{part}</code>")
        else:
            part = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", part)
            part = re.sub(r"\*(?!\s)([^*]+?)\*", r"<em>\1</em>", part)
            out.append(part)
    return "".join(out)


def md_to_html(md):
    lines = md.split("\n")
    html, i, n = [], 0, len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("```"):                      # fenced code
            i += 1
            buf = []
            while i < n and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            html.append("<pre>" + html_mod.escape("\n".join(buf)) + "</pre>")
            continue
        if not stripped:
            i += 1
            continue
        m = re.match(r"^(#{1,3})\s+(.*)$", stripped)
        if m:
            lvl = len(m.group(1))
            html.append(f"<h{lvl}>{inline_fmt(m.group(2))}</h{lvl}>")
            i += 1
            continue
        if stripped == "---":
            html.append("<hr>")
            i += 1
            continue
        if stripped.startswith("|"):                        # pipe table
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rows.append(cells)
                i += 1
            out = ['<table border="1">']
            for r, cells in enumerate(rows):
                if all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                    continue                                 # separator row
                tag = "th" if r == 0 else "td"
                out.append("<tr>" + "".join(f"<{tag}>{inline_fmt(c)}</{tag}>"
                                            for c in cells) + "</tr>")
            out.append("</table>")
            html.append("\n".join(out))
            continue
        if re.match(r"^[-*]\s+", stripped):                 # bullet list
            html.append("<ul>")
            while i < n and re.match(r"^[-*]\s+", lines[i].strip()):
                html.append("<li>" + inline_fmt(re.sub(r"^[-*]\s+", "",
                                                       lines[i].strip())) + "</li>")
                i += 1
            html.append("</ul>")
            continue
        if re.match(r"^\d+\.\s+", stripped):                # numbered list
            html.append("<ol>")
            while i < n and re.match(r"^\d+\.\s+", lines[i].strip()):
                html.append("<li>" + inline_fmt(re.sub(r"^\d+\.\s+", "",
                                                       lines[i].strip())) + "</li>")
                i += 1
            html.append("</ol>")
            continue
        para = []                                            # paragraph
        while i < n and lines[i].strip() and not re.match(
                r"^(#{1,3}\s|---|\||```|[-*]\s|\d+\.\s)", lines[i].strip()):
            para.append(inline_fmt(lines[i].strip()))
            i += 1
        html.append("<p>" + "<br>".join(para) + "</p>")
    return "\n".join(html)


def main():
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        sys.exit("libreoffice/soffice not found")
    profile = os.path.join(SCRATCH, "lo_profile_courses_pdf")
    built = []
    for stem in FILES:
        md_path = os.path.join(COURSES, stem + ".md")
        html_path = os.path.join(SCRATCH, stem + ".html")
        pdf_path = os.path.join(COURSES, stem + ".pdf")
        md_text = open(md_path, encoding="utf-8").read()
        title = re.search(r"^#\s+(.*)$", md_text, re.M).group(1)
        body = md_to_html(md_text)
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(f"<!DOCTYPE html><html><head><meta charset='utf-8'>"
                    f"<title>{html_mod.escape(title)}</title>"
                    f"<style>{CSS}</style></head><body>{body}</body></html>")
        res = subprocess.run(
            [soffice, f"-env:UserInstallation=file://{profile}",
             "--headless", "--norestore",
             "--convert-to", "pdf:writer_web_pdf_Export",
             "--outdir", SCRATCH, html_path],
            capture_output=True, text=True, timeout=180)
        produced = os.path.join(SCRATCH, stem + ".pdf")
        if not os.path.exists(produced):
            sys.exit(f"PDF not produced for {stem}: {res.stderr}")
        shutil.move(produced, pdf_path)
        built.append((stem, os.path.getsize(pdf_path)))
    for stem, size in built:
        print(f"BUILT courses/{stem}.pdf ({size:,} bytes)")
    print("BUILD DONE")


if __name__ == "__main__":
    main()
