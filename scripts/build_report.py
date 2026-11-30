"""Assemble the final report from the team's section files into one HTML page and one PDF.

    python scripts/build_report.py            # report/report.html + report/report.pdf
    python scripts/build_report.py --no-pdf   # HTML only

``report/outline.yaml`` lists the chapters in the brief's order. Each chapter is a list of items:

* ``{from: docs/report/x.md, section: "Heading"}``: that section of a member's file (up to the
  next heading of the same or higher level). Its own heading is replaced by the chapter heading,
  or by ``title:`` if given, and its sub-headings are shifted to fit.
* ``{file: report/intro.md}``: a whole file.
* ``{figure: path.png, caption: "..."}`` and ``{table: path.md, caption: "..."}``.
* ``{todo: "what is missing", owner: Name}``: a visible placeholder.

A missing file, section, figure or table never stops the build: it becomes a TODO box naming
the owner, so the report can be built at any time and fills in as sections land. The build
prints every TODO left.
"""
from __future__ import annotations

import argparse
import html
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import markdown
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTLINE = REPO_ROOT / "report" / "outline.yaml"
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
EDGE_PATHS = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]


@dataclass
class Report:
    parts: list[str] = field(default_factory=list)
    todos: list[str] = field(default_factory=list)

    def todo(self, what: str, owner: str | None) -> None:
        who = f" ({owner})" if owner else ""
        self.todos.append(f"{what}{who}")
        self.parts.append(f'\n<div class="todo"><b>TODO{html.escape(who)}:</b> {html.escape(what)}</div>\n')


def _norm(title: str) -> str:
    """Heading text without numbering like '2.' or '4.3', for matching."""
    return re.sub(r"^\d+(\.\d+)*\.?\s+", "", title).strip().lower()


def extract_section(text: str, section: str) -> tuple[int, str] | None:
    """(level, body) of the first heading matching ``section``; body excludes the heading."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        m = HEADING.match(line)
        if m and _norm(m[2]) == _norm(section):
            level = len(m[1])
            body = []
            for nxt in lines[i + 1:]:
                n = HEADING.match(nxt)
                if n and len(n[1]) <= level:
                    break
                body.append(nxt)
            return level, "\n".join(body).strip("\n")
    return None


def shift_headings(body: str, by: int) -> str:
    """Move every heading ``by`` levels and drop its own numbering (the report numbers headings)."""
    def repl(m):
        title = re.sub(r"^\d+(\.\d+)*\.?\s+", "", m[2])
        return "#" * min(6, max(1, len(m[1]) + by)) + " " + title
    return "\n".join(HEADING.sub(repl, line) if HEADING.match(line) else line for line in body.splitlines())


def _rel(path: Path, out_dir: Path) -> str:
    return Path(os.path.relpath(path, out_dir)).as_posix()


def add_item(report: Report, item: dict, level: int, out_dir: Path, root: Path) -> None:
    owner = item.get("owner")
    title = item.get("title")
    if title:
        report.parts.append(f"\n{'#' * level} {title}\n")
    sub = level + (1 if title else 0)

    if "todo" in item:
        report.todo(item["todo"], owner)
    elif "file" in item:
        path = root / item["file"]
        if path.is_file():
            report.parts.append(shift_headings(path.read_text(encoding="utf-8"), sub - 1))
        else:
            report.todo(f"missing file {item['file']}", owner)
    elif "from" in item:
        path = root / item["from"]
        found = extract_section(path.read_text(encoding="utf-8"), item["section"]) if path.is_file() else None
        if found is None:
            report.todo(f"section '{item['section']}' from {item['from']}", owner)
        else:
            src_level, body = found  # the source heading is dropped; its children land at level ``sub``
            report.parts.append(shift_headings(body, sub - src_level - 1))
    elif "figure" in item:
        path = root / item["figure"]
        if path.is_file():
            cap = html.escape(item.get("caption", ""))
            report.parts.append(f'\n<figure><img src="{_rel(path, out_dir)}" alt="{cap}">'
                                f"<figcaption>{cap}</figcaption></figure>\n")
        else:
            report.todo(f"figure {item['figure']}", owner)
    elif "table" in item:
        path = root / item["table"]
        if path.is_file():
            if item.get("caption"):
                report.parts.append(f"\n*{item['caption']}*\n")
            report.parts.append("\n" + path.read_text(encoding="utf-8") + "\n")
        else:
            report.todo(f"table {item['table']}", owner)
    else:
        raise ValueError(f"unknown outline item: {item}")


def build_markdown(outline: dict, out_dir: Path, root: Path = REPO_ROOT) -> Report:
    report = Report()
    for chapter in outline["chapters"]:
        report.parts.append(f"\n## {chapter['title']}\n")
        for item in chapter.get("items", []):
            add_item(report, item, 3, out_dir, root)
    return report


CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #1b2733;
       max-width: 52rem; margin: 2rem auto; padding: 0 1rem; background: #fff; }
h1 { font-size: 20pt; margin-bottom: .2rem; }
.meta { color: #4a5a6a; margin-bottom: 1.5rem; }
body { counter-reset: h2; }
h2 { counter-reset: h3; border-bottom: 1px solid #cfd8e0; padding-bottom: .2rem; margin-top: 1.8rem;
     break-after: avoid; }
h2::before { counter-increment: h2; content: counter(h2) ". "; }
h3::before { counter-increment: h3; content: counter(h2) "." counter(h3) " "; }
h3, h4 { break-after: avoid; }
table { border-collapse: collapse; margin: .6rem 0 1rem; font-size: 8.5pt; width: 100%; break-inside: auto; }
th, td { border: 1px solid #d6dee6; padding: 3px 5px; vertical-align: top; }
th { background: #eef3f7; }
tr { break-inside: avoid; }
code { font-size: 9pt; background: #f2f5f8; padding: 0 2px; }
pre { background: #f2f5f8; padding: .5rem; overflow-x: auto; font-size: 8.5pt; }
figure { margin: 1rem 0; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; max-height: 120mm; }
figcaption { font-size: 9pt; color: #4a5a6a; margin-top: .3rem; }
.todo { border: 2px dashed #c0392b; background: #fdf0ee; color: #8e2a1f; padding: .5rem .7rem; margin: .7rem 0; }
"""


def render_html(outline: dict, body_md: str) -> str:
    body = markdown.markdown(body_md, extensions=["tables", "fenced_code", "sane_lists"])
    meta = " · ".join(html.escape(x) for x in outline.get("meta", []))
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(outline['title'])}</title>"
            f"<style>{CSS}</style></head><body><h1>{html.escape(outline['title'])}</h1>"
            f"<div class='meta'>{meta}</div>{body}</body></html>")


def print_pdf(html_path: Path, pdf_path: Path) -> None:
    edge = next((p for p in EDGE_PATHS if p.is_file()), None) or shutil.which("msedge")
    if not edge:
        raise SystemExit("Microsoft Edge not found: open report/report.html and print it to PDF instead.")
    subprocess.run([str(edge), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--outline", type=Path, default=OUTLINE)
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args(argv)

    outline = yaml.safe_load(args.outline.read_text(encoding="utf-8"))
    out_dir = args.outline.parent
    report = build_markdown(outline, out_dir)
    html_path = out_dir / "report.html"
    html_path.write_text(render_html(outline, "\n".join(report.parts)), encoding="utf-8")
    print(f"wrote {html_path}")
    if not args.no_pdf:
        pdf_path = out_dir / "report.pdf"
        print_pdf(html_path, pdf_path)
        print(f"wrote {pdf_path}")
    if report.todos:
        print(f"{len(report.todos)} TODO(s) left:\n  " + "\n  ".join(report.todos))


if __name__ == "__main__":
    main()
