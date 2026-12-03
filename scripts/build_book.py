"""Build the assignment's static notebook book using the Python standard library.

This deliberately implements the Markdown subset used by this repository rather
than depending on a notebook, Markdown, YAML, or website-building package. It
renders saved outputs; execute notebooks separately with notebook_runtime.py.
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import re
import shutil
from urllib.parse import quote, unquote, urlsplit, urlunsplit


def _text(value):
    return "".join(value) if isinstance(value, list) else str(value)


_SYMBOLS = {
    "alpha": "α", "mu": "μ", "sigma": "σ", "Sigma": "Σ", "nu": "ν",
    "pi": "π", "lambda": "λ", "Phi": "Φ", "chi": "χ", "ell": "ℓ",
    "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "in": "∈",
    "sum": "∑", "prod": "∏", "cap": "∩", "cup": "∪", "mid": "|",
    "lvert": "|", "rvert": "|", "lceil": "⌈", "rceil": "⌉",
    "times": "×", "cdot": "·", "infty": "∞", "neq": "≠",
}


class _Math:
    """Small TeX-to-native-MathML renderer for the formulas in this book."""

    def __init__(self, source):
        self.tokens = re.findall(r"\\[A-Za-z]+|\\.|\d+(?:\.\d+)?|[^\s]", source)
        self.position = 0

    def group(self):
        if self.position >= len(self.tokens):
            return "<mrow></mrow>"
        token = self.tokens[self.position]
        self.position += 1
        if token == "{":
            return self.row("}")
        if token.startswith("\\"):
            name = token[1:]
            if name in ("left", "right"):
                return self.group()
            if name in ("quad", "qquad", ",", ";"):
                return '<mspace width="1em"/>'
            if name == "frac":
                return f"<mfrac>{self.group()}{self.group()}</mfrac>"
            if name == "sqrt":
                return f"<msqrt>{self.group()}</msqrt>"
            if name in ("bar", "hat", "tilde"):
                accent = {"bar": "¯", "hat": "^", "tilde": "~"}[name]
                return f"<mover>{self.group()}<mo>{accent}</mo></mover>"
            if name in ("mathrm", "operatorname", "text", "mathbf", "mathbb"):
                return '<mstyle mathvariant="normal">' + self.group() + "</mstyle>"
            if name in _SYMBOLS:
                return "<mo>" + _SYMBOLS[name] + "</mo>"
            return "<mi>" + html.escape(name) + "</mi>"
        tag = "mn" if token[0].isdigit() else "mi" if token.isalpha() else "mo"
        return f"<{tag}>{html.escape(token)}</{tag}>"

    def row(self, stop=None):
        parts = []
        while self.position < len(self.tokens):
            if self.tokens[self.position] == stop:
                self.position += 1
                break
            base = self.group()
            scripts = {}
            while self.position < len(self.tokens) and self.tokens[self.position] in ("_", "^"):
                marker = self.tokens[self.position]
                self.position += 1
                scripts[marker] = self.group()
            if "_" in scripts and "^" in scripts:
                base = f'<msubsup>{base}{scripts["_"]}{scripts["^"]}</msubsup>'
            elif "_" in scripts:
                base = f'<msub>{base}{scripts["_"]}</msub>'
            elif "^" in scripts:
                base = f'<msup>{base}{scripts["^"]}</msup>'
            parts.append(base)
        return "<mrow>" + "".join(parts) + "</mrow>"


def math_html(source, block=False):
    mode = "block" if block else "inline"
    return (f'<math xmlns="http://www.w3.org/1998/Math/MathML" display="{mode}" '
            f'aria-label="{html.escape(source, quote=True)}">{_Math(source).row()}</math>')


def inline_markdown(source):
    saved = []

    def keep(markup):
        saved.append(markup)
        return f"\x00{len(saved) - 1}\x00"

    source = re.sub(r"`([^`]+)`", lambda m: keep("<code>" + html.escape(m[1]) + "</code>"), source)
    source = re.sub(r"\$([^$\n]+)\$", lambda m: keep(math_html(m[1])), source)
    source = html.escape(source)

    def link(match):
        label, url = match[1], html.unescape(match[2])
        if url.lower().startswith(("javascript:", "data:", "vbscript:")):
            return label
        if url.endswith(".ipynb"):
            url = url[:-6] + ".html"
        return f'<a href="{html.escape(url, quote=True)}">{label}</a>'

    source = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, source)
    source = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", source)
    source = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", source)
    source = re.sub(r"\x00(\d+)\x00", lambda m: saved[int(m[1])], source)
    return source


def render_markdown(source):
    """Render repository Markdown, preserving code, tables, lists, and formulas."""
    lines = source.splitlines()
    rendered, paragraph, listing = [], [], None

    def flush():
        nonlocal listing
        if paragraph:
            rendered.append("<p>" + inline_markdown(" ".join(paragraph)) + "</p>")
            paragraph.clear()
        if listing:
            rendered.append(f"</{listing}>")
            listing = None

    position = 0
    while position < len(lines):
        line = lines[position]
        stripped = line.strip()
        if stripped.startswith("```"):
            flush()
            kind = stripped[3:].strip()
            block = []
            position += 1
            while position < len(lines) and not lines[position].strip().startswith("```"):
                block.append(lines[position])
                position += 1
            if kind.startswith("{"):
                rendered.append('<aside class="admonition">' + render_markdown("\n".join(block)) + "</aside>")
            else:
                rendered.append("<pre><code>" + html.escape("\n".join(block)) + "</code></pre>")
        elif stripped.startswith("$$"):
            flush()
            block = [stripped[2:]]
            while not block[-1].endswith("$$") and position + 1 < len(lines):
                position += 1
                block.append(lines[position])
            formula = "\n".join(block)
            if formula.endswith("$$"):
                formula = formula[:-2]
            rendered.append(math_html(formula, block=True))
        elif re.match(r"^#{1,6}\s", stripped):
            flush()
            heading, label = stripped.split(" ", 1)
            anchor = re.sub(r"[^\w-]+", "-", label.lower()).strip("-")
            level = len(heading)
            rendered.append(f'<h{level} id="{anchor}">{inline_markdown(label)}</h{level}>')
        elif "|" in line and position + 1 < len(lines) and re.match(r"^\s*\|?\s*:?-{3,}", lines[position + 1]):
            flush()

            def cells(row):
                return [inline_markdown(cell.strip()) for cell in row.strip().strip("|").split("|")]

            rendered.append('<div class="table-scroll"><table><thead><tr>' + "".join(
                "<th>" + cell + "</th>" for cell in cells(line)) + "</tr></thead><tbody>")
            position += 2
            while position < len(lines) and "|" in lines[position] and lines[position].strip():
                rendered.append("<tr>" + "".join("<td>" + cell + "</td>" for cell in cells(lines[position])) + "</tr>")
                position += 1
            rendered.append("</tbody></table></div>")
            continue
        elif re.match(r"^\s*(?:[-*+] |\d+\. )", line):
            if paragraph:
                rendered.append("<p>" + inline_markdown(" ".join(paragraph)) + "</p>")
                paragraph.clear()
            marker, item = re.split(r"\s+", stripped, maxsplit=1)
            kind = "ol" if marker[0].isdigit() else "ul"
            if listing != kind:
                if listing:
                    rendered.append(f"</{listing}>")
                rendered.append(f"<{kind}>")
                listing = kind
            rendered.append("<li>" + inline_markdown(item) + "</li>")
        elif not stripped:
            flush()
        elif stripped.startswith(">"):
            flush()
            rendered.append("<blockquote>" + inline_markdown(stripped[1:].lstrip()) + "</blockquote>")
        elif stripped == "---":
            flush()
            rendered.append("<hr>")
        else:
            if listing and line[:1].isspace():
                rendered[-1] = rendered[-1].removesuffix("</li>") + " " + inline_markdown(stripped) + "</li>"
            else:
                flush_listing = listing is not None
                if flush_listing:
                    flush()
                paragraph.append(stripped)
        position += 1
    flush()
    return "\n".join(rendered)


def render_notebook(notebook, name="notebook"):
    cells = []
    for number, cell in enumerate(notebook.get("cells", []), 1):
        source = _text(cell.get("source", ""))
        if cell.get("cell_type") == "markdown":
            cells.append(render_markdown(source))
        elif cell.get("cell_type") == "code":
            cells.append('<details class="code-cell"><summary>Python source</summary><pre><code>'
                         + html.escape(source) + "</code></pre></details>")
            for output in cell.get("outputs", []):
                if output.get("output_type") == "error":
                    raise ValueError(f"{name}, cell {number}: saved runtime error "
                                     f"{output.get('ename', '')}: {output.get('evalue', '')}")
                data = output.get("data", {})
                if "text/html" in data:
                    cells.append('<div class="table-scroll">' + _text(data["text/html"]) + "</div>")
                elif "image/png" in data:
                    image = _text(data["image/png"]).replace("\n", "")
                    cells.append(f'<figure><img alt="Notebook plot" src="data:image/png;base64,{image}"></figure>')
                elif "image/svg+xml" in data:
                    cells.append("<figure>" + _text(data["image/svg+xml"]) + "</figure>")
                elif "text/markdown" in data:
                    cells.append(render_markdown(_text(data["text/markdown"])))
                elif "text/plain" in data:
                    cells.append("<pre>" + html.escape(_text(data["text/plain"])) + "</pre>")
                elif "text" in output:
                    cells.append("<pre>" + html.escape(_text(output["text"])) + "</pre>")
    return "\n".join(cells)


_STYLE = """
:root{font:16px/1.65 system-ui,sans-serif;color:#203040;background:#f6f8fb}
*{box-sizing:border-box}body{margin:0}a{color:#155e98}nav{position:fixed;inset:0 auto 0 0;
width:255px;background:#172e44;color:#fff;padding:28px 22px;overflow:auto}nav a{display:block;
color:#dceafa;text-decoration:none;padding:9px 0}nav a[aria-current]{color:#fff;font-weight:700}
nav strong{font-size:19px}main{margin-left:255px;padding:35px 5vw 70px;max-width:1500px}
article{background:#fff;padding:30px 40px;border:1px solid #e0e7ee;border-radius:10px}
h1,h2,h3{line-height:1.3;color:#15334c}h1{font-size:2rem}h2{margin-top:2em}
pre{background:#f3f6f9;padding:15px;overflow:auto;font-size:.85rem;line-height:1.5}
code{font: .89em ui-monospace,monospace;background:#f1f4f7;padding:2px 4px}
pre code{padding:0;background:none}.code-cell{margin:18px 0}summary{cursor:pointer;color:#466680}
.table-scroll{overflow:auto;margin:20px 0}table{border-collapse:collapse;max-width:100%;font-size:.87rem}
th,td{border:1px solid #dfe6ee;padding:8px 12px;text-align:left}th{background:#edf3f8}
figure{margin:22px 0}img{max-width:100%;height:auto}blockquote,.admonition{border-left:4px solid #508bb8;
padding:10px 20px;margin:20px 0;background:#eef6fc}math[display=block]{overflow:auto;padding:15px 0}
footer{margin-top:24px;font-size:.85rem;color:#637486}
@media(max-width:800px){nav{position:static;width:auto;padding:16px 22px}nav a{display:inline-block;
margin-right:18px}main{margin:0;padding:16px}article{padding:20px}h1{font-size:1.65rem}}
"""


def _chapter_paths(source):
    toc = source / "_toc.yml"
    stems = re.findall(r"^\s*(?:root:\s*|-\s*file:\s*)([\w/-]+)\s*$", toc.read_text(encoding="utf-8"), re.M)
    if not stems:
        raise ValueError(f"No root or chapter files found in {toc}")
    paths = []
    for stem in stems:
        candidates = [source / (stem + extension) for extension in (".md", ".ipynb")]
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"Chapter {stem!r} from {toc} is missing")
        paths.append(path)
    return paths


def _result_links(content, chapter, source, assets):
    """Keep linked CSV/JSON evidence accessible from the flat HTML chapters."""
    def replace(match):
        url = urlsplit(html.unescape(match[1]))
        if url.scheme or url.netloc or not url.path.endswith((".csv", ".json")):
            return match[0]
        path = (chapter.parent / unquote(url.path)).resolve()
        if not path.is_relative_to((source / "results").resolve()):
            return match[0]
        if not path.is_file():
            raise FileNotFoundError(f"Linked result file from {chapter.name} is missing: {path}")
        relative = path.relative_to(source)
        assets[relative] = path
        target = urlunsplit(("", "", quote(relative.as_posix()), url.query, url.fragment))
        return f'href="{html.escape(target, quote=True)}"'

    return re.sub(r'href="([^"]+)"', replace, content)


def build_book(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    paths = _chapter_paths(source)
    config = source / "_config.yml"
    config_title = re.search(r"^title:\s*(.+)$", config.read_text(encoding="utf-8"), re.M) if config.exists() else None
    book_title = config_title[1].strip().strip('\"\'') if config_title else "24127478 · Data Preprocessing"
    chapters, assets = [], {}
    # Validate and render every chapter before writing any HTML.
    for path in paths:
        if path.suffix == ".ipynb":
            notebook = json.loads(path.read_text(encoding="utf-8"))
            content = render_notebook(notebook, path.name)
            markdown = "\n".join(_text(c.get("source", "")) for c in notebook["cells"] if c.get("cell_type") == "markdown")
        else:
            markdown = path.read_text(encoding="utf-8")
            content = render_markdown(markdown)
        content = _result_links(content, path, source, assets)
        title_match = re.search(r"^#\s+(.+)$", markdown, re.M)
        title = title_match[1] if title_match else path.stem.replace("_", " ")
        chapters.append((path.stem, title, content))
    output.mkdir(parents=True, exist_ok=True)
    for stem, title, content in chapters:
        navigation = "".join(
            f'<a href="{other}.html"' + (' aria-current="page"' if stem == other else "")
            + ">" + html.escape(label) + "</a>" for other, label, _ in chapters)
        page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
                f'<meta name="viewport" content="width=device-width, initial-scale=1">'
                f'<title>{html.escape(title)}</title><style>{_STYLE}</style></head>'
                f'<body><nav aria-label="Chapters"><strong>{html.escape(book_title)}</strong>{navigation}</nav>'
                f'<main><article>{content}</article><footer>Built from repository notebooks with Python standard library tools.</footer>'
                '</main></body></html>')
        (output / (stem + ".html")).write_text(page, encoding="utf-8")
    for relative, path in assets.items():
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.resolve() != path:
            shutil.copyfile(path, destination)
    shutil.copyfile(output / (chapters[0][0] + ".html"), output / "index.html")
    (output / ".nojekyll").write_text("", encoding="utf-8")
    return len(chapters)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = Path(__file__).resolve().parents[1]
    parser.add_argument("--source", type=Path, default=source)
    parser.add_argument("--output", type=Path, default=source / "_build" / "html")
    args = parser.parse_args()
    count = build_book(args.source, args.output)
    print(f"Built {count} chapters at {args.output.resolve() / 'index.html'}")


if __name__ == "__main__":
    main()
