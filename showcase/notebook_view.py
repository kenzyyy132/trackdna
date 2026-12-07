"""
Read-only renderer for executed Jupyter notebooks (used by the ML Notebook page).

It shows the SAVED source and the SAVED outputs of a cell exactly as they are stored in the .ipynb file.
Nothing is executed: no notebook code runs in the app and no model is trained.

Supported output types: stream text, text/plain, text/markdown, text/html (sanitised), image/png,
image/jpeg, image/svg+xml (shown as an <img>, so scripts in it cannot run) and error tracebacks.
"""

import base64
import html
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPO_BLOB = "https://github.com/kenzyyy132/trackdna/blob/main/"
NOTEBOOKS = {
    "M": {"path": "notebooks/TRACK_DNA.ipynb", "label": "Main notebook"},
    "A": {"path": "notebooks/TRACK_DNA_Academic_Appendix.ipynb", "label": "Academic appendix"},
}
LONG_TEXT_LINES = 40      # longer text outputs get a scrollable box (still shown, not collapsed)
LONG_HTML_CHARS = 12000   # longer HTML tables get a scrollable box

# ----------------------------------------------------------------------------- HTML sanitising
ALLOWED_TAGS = {"table", "thead", "tbody", "tfoot", "tr", "th", "td", "caption", "colgroup", "col", "div", "span",
                "p", "br", "b", "strong", "i", "em", "u", "code", "pre", "ul", "ol", "li", "sub", "sup", "small",
                "hr", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote"}
ALLOWED_ATTRS = {"colspan", "rowspan", "class", "title", "align", "valign"}
DROP_WITH_CONTENT = {"script", "style", "iframe", "object", "embed", "noscript", "template", "svg", "math",
                     "link", "meta", "base", "form", "input", "button", "textarea", "select"}
VOID_TAGS = {"br", "hr", "col"}


class _Sanitizer(HTMLParser):
    """Whitelist sanitiser: keeps table/text markup, drops scripts, styles, event handlers, links and URLs."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in DROP_WITH_CONTENT:
            if tag not in VOID_TAGS:
                self.skip += 1
            return
        if self.skip or tag not in ALLOWED_TAGS:
            return
        kept = "".join(f' {k}="{html.escape(v or "", quote=True)}"' for k, v in attrs
                       if k in ALLOWED_ATTRS and v is not None and not re.search(r"[<>]|javascript:|expression\(",
                                                                                 v, re.I))
        self.out.append(f"<{tag}{kept}>")

    def handle_startendtag(self, tag, attrs):
        if tag in DROP_WITH_CONTENT or self.skip or tag not in ALLOWED_TAGS:
            return
        self.out.append(f"<{tag}>")

    def handle_endtag(self, tag):
        if tag in DROP_WITH_CONTENT:
            self.skip = max(0, self.skip - 1)
            return
        if self.skip or tag not in ALLOWED_TAGS or tag in VOID_TAGS:
            return
        self.out.append(f"</{tag}>")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(html.escape(data, quote=False))


def sanitize_html(raw):
    parser = _Sanitizer()
    parser.feed(raw)
    parser.close()
    return "".join(parser.out)


ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


# ----------------------------------------------------------------------------- loading
def _text(value):
    return "".join(value) if isinstance(value, list) else (value or "")


def _outputs(cell):
    """Convert the saved outputs of one code cell into simple display items (consecutive streams merged)."""
    items = []
    for out in cell.get("outputs", []):
        kind = out.get("output_type")
        if kind == "stream":
            text = _text(out.get("text"))
            name = out.get("name", "stdout")
            if items and items[-1]["kind"] == "stream" and items[-1]["name"] == name:
                items[-1]["data"] += text
            else:
                items.append({"kind": "stream", "name": name, "data": text})
        elif kind in ("display_data", "execute_result"):
            data = out.get("data", {})
            if "image/png" in data or "image/jpeg" in data:
                mime = "image/png" if "image/png" in data else "image/jpeg"
                items.append({"kind": "image", "data": base64.b64decode(_text(data[mime]))})
            elif "image/svg+xml" in data:
                svg = _text(data["image/svg+xml"]).encode("utf-8")
                items.append({"kind": "svg", "data": base64.b64encode(svg).decode("ascii")})
            elif "text/html" in data:
                items.append({"kind": "html", "data": sanitize_html(_text(data["text/html"]))})
            elif "text/markdown" in data:
                items.append({"kind": "markdown", "data": _text(data["text/markdown"])})
            elif "text/plain" in data:
                items.append({"kind": "text", "data": _text(data["text/plain"])})
        elif kind == "error":
            trace = "\n".join(ANSI.sub("", line) for line in out.get("traceback", []))
            items.append({"kind": "error", "data": trace or f"{out.get('ename')}: {out.get('evalue')}"})
    return items


@st.cache_data(show_spinner="Reading the executed notebooks ...")
def load_notebook(key, _mtime=None):
    """Parse one notebook once (cached). Returns its cells with source, execution count and display items."""
    path = ROOT / NOTEBOOKS[key]["path"]
    nb = json.loads(path.read_text(encoding="utf-8"))
    cells = []
    for index, cell in enumerate(nb["cells"]):
        cells.append({"index": index, "type": cell["cell_type"], "source": _text(cell.get("source")),
                      "count": cell.get("execution_count"),
                      "outputs": _outputs(cell) if cell["cell_type"] == "code" else []})
    return {"cells": cells, "kernel": nb.get("metadata", {}).get("kernelspec", {}).get("display_name", "")}


def notebook(key):
    path = ROOT / NOTEBOOKS[key]["path"]
    return load_notebook(key, path.stat().st_mtime if path.exists() else None)


# ----------------------------------------------------------------------------- markdown helpers
def split_source(text, marker):
    """Split a markdown cell at the first occurrence of `marker` -> (before, from_marker)."""
    pos = text.find(marker)
    if pos < 0:
        raise ValueError(f"marker {marker!r} not found")
    return text[:pos], text[pos:]


def _demote_headings(text, levels=2):
    return re.sub(r"^(#{1,6})(?=\s)", lambda m: "#" * min(6, len(m.group(1)) + levels), text, flags=re.M)


def _absolute_links(text, base_dir="notebooks/"):
    def fix(match):
        label, target = match.group(1), match.group(2)
        if re.match(r"^(https?:|mailto:|#)", target):
            return match.group(0)
        return f"[{label}]({urljoin(REPO_BLOB + base_dir, target)})"
    return re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", fix, text)


def escape_pipes_in_math(text):
    """Inside $...$ a literal | would split a markdown table cell; \\vert renders the same symbol."""
    return re.sub(r"\$[^$\n]+\$", lambda m: m.group(0).replace("|", r"\vert "), text)


def show_markdown(text):
    st.markdown(escape_pipes_in_math(_absolute_links(_demote_headings(text))))


# ----------------------------------------------------------------------------- rendering
def anchor_id(key, cell):
    return f"{'main' if key == 'M' else 'appendix'}-cell-{cell['index']}"


def cell_label(key, cell):
    label = NOTEBOOKS[key]["label"]
    if cell["type"] == "code":
        count = cell["count"] if cell["count"] is not None else " "
        return f"{label} · In [{count}] · cell {cell['index']}"
    return f"{label} · text cell {cell['index']}"


def render_output(item):
    kind, data = item["kind"], item["data"]
    if kind in ("stream", "text"):
        lines = data.rstrip("\n").count("\n") + 1
        st.code(data.rstrip("\n"), language="text", wrap_lines=True,
                height=380 if lines > LONG_TEXT_LINES else "content")
    elif kind == "image":
        st.image(data, width="stretch")
    elif kind == "svg":
        st.html(f'<img alt="notebook figure" style="max-width:100%" src="data:image/svg+xml;base64,{data}">')
    elif kind == "html":
        body = f'<div class="nb-html">{data}</div>'
        if len(data) > LONG_HTML_CHARS:
            with st.container(height=440):
                st.html(body)
        else:
            st.html(body)
    elif kind == "markdown":
        show_markdown(data)
    elif kind == "error":
        st.code(data, language="text", wrap_lines=True)


def render_cell(key, index, part=None, marker=None):
    """Render one saved notebook cell: label, source and saved outputs. part='before'/'from' splits markdown."""
    cell = notebook(key)["cells"][index]
    if part is None:
        st.markdown(f'<div id="{anchor_id(key, cell)}" class="nb-label">{cell_label(key, cell)}</div>',
                    unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="nb-label">{cell_label(key, cell)} · {"part 1" if part == "before" else "part 2"}'
                    f'</div>', unsafe_allow_html=True)
    if cell["type"] == "markdown":
        text = cell["source"]
        if part is not None:
            text = split_source(text, marker)[0 if part == "before" else 1]
        with st.container(border=False):
            show_markdown(text)
        return
    if cell["type"] != "code":
        return
    st.code(cell["source"], language="python", line_numbers=True)
    if not cell["outputs"]:
        st.markdown('<div class="nb-out-label">Out · this cell has no saved output</div>', unsafe_allow_html=True)
        return
    st.markdown(f'<div class="nb-out-label">Out [{cell["count"]}] · saved output</div>', unsafe_allow_html=True)
    for item in cell["outputs"]:
        render_output(item)


def cell_link(key, index, text=None):
    cell = notebook(key)["cells"][index]
    return f"[{text or cell_label(key, cell)}](#{anchor_id(key, cell)})"


CSS = """
<style>
.nb-label { font-family: ui-monospace, 'Cascadia Mono', Consolas, monospace; font-size: .74rem; color: #9A9BA6;
            margin: 1.1rem 0 .15rem 0; letter-spacing: .02em; }
.nb-out-label { font-family: ui-monospace, Consolas, monospace; font-size: .72rem; color: #E10600;
                margin: .1rem 0 .1rem 0; }
.nb-html { overflow-x: auto; max-width: 100%; }
.nb-html table { border-collapse: collapse; font-size: .78rem; font-family: ui-monospace, Consolas, monospace;
                 margin: .2rem 0 .6rem 0; }
.nb-html th, .nb-html td { border-bottom: 1px solid rgba(160,160,170,.25); padding: 3px 9px; text-align: right;
                           white-space: nowrap; color: #E6E6EA; }
.nb-html thead th { border-bottom: 1px solid rgba(225,6,0,.6); font-weight: 600; }
.nb-html tbody th { font-weight: 600; text-align: left; color: #C9CAD1; }
.nb-group { border-top: 3px solid #E10600; margin-top: 2.2rem; padding-top: .3rem; }
.nb-note { border-left: 3px solid #FFB800; background: rgba(255,184,0,.06); padding: .55rem .8rem;
           margin: .6rem 0; font-size: .9rem; }
.nb-note .t { color: #FFB800; font-size: .72rem; letter-spacing: .08em; text-transform: uppercase; }
.nb-src { font-family: ui-monospace, Consolas, monospace; font-size: .74rem; color: #00D2BE;
          margin: 1.1rem 0 .15rem 0; }
@media (max-width: 640px) { .nb-html table { font-size: .7rem; } }
</style>
"""


def cell_href(key, index, text):
    """HTML link to a rendered cell (for use inside HTML labels, where markdown links do not render)."""
    cell = notebook(key)["cells"][index]
    return f'<a href="#{anchor_id(key, cell)}">{html.escape(text)}</a>'
