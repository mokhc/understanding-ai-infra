#!/usr/bin/env python3
"""Build a dependency-free static HTML reading site from the book's Markdown.

The output is a set of plain ``.html`` files plus ``assets/`` and ``figures/``
that can be opened straight from disk or served by any static host (for example
GitHub Pages). There is no client build step and no server, and no client-side
math library: the book's LaTeX math is compiled to native MathML at build time
by the vendored TeX->MathML compiler in ``tools/`` (which needs only Node.js on
PATH -- no ``npm install`` and no network access).

Sources live in ``content/`` (the book's English Markdown) and the figures in
``figures/`` (the book's PDF figures converted to standalone SVG with
``pdftocairo -svg``). Because the Markdown is authored for Pandoc/LaTeX, the
builder normalises a few constructs:

* Pandoc attribute blocks (``{.unnumbered}``) are stripped; explicit heading ids
  written as ``<a id="..."></a>`` before a heading are lifted onto it.
* ``$...$`` / ``$$...$$`` math is protected from the Markdown parser and turned
  into native MathML (compiled once per distinct formula and memoised).
* A standalone figure (an image whose alt text carries its caption) becomes a
  ``<figure>`` with a visible ``<figcaption>`` and a stable ``#figure-n-m`` id.
* Blockquotes become callout boxes, classified by their bold leading label
  (Experiment / Example / Exercise / Case).

Usage:
    py -3.11 build_site.py
"""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
from pathlib import Path

from markdown_it import MarkdownIt
from mdit_py_plugins.footnote import footnote_plugin

ROOT = Path(__file__).resolve().parent
CONTENT = ROOT / "content"
TOOLS = ROOT / "tools"

SITE_TITLE = "AI Infrastructure"
SITE_SUBTITLE = "Quantitative Analysis and System Design"
SITE_AUTHOR = "Bojie Li"
HERO_LINE = "What is moved \u00b7 how much \u00b7 how many times \u00b7 through where \u00b7 who waits"
REPO_URL = "https://github.com/bojieli/ai-infra-book"
REPO_LABEL = "bojieli/ai-infra-book"
PDF_URL = "https://github.com/bojieli/ai-infra-book/releases/latest/download/AI-Infra-Book-EN.pdf"
LICENSE_NAME = "Apache License 2.0"
CODE_LICENSE_NAME = "MIT License"

# Source Markdown file -> page slug, in reading order.
BOOK = [
    ("introduction.md", "introduction"),
    ("chapter01.md", "chapter01"),
    ("chapter02.md", "chapter02"),
    ("chapter03.md", "chapter03"),
    ("chapter04.md", "chapter04"),
    ("chapter05.md", "chapter05"),
    ("chapter06.md", "chapter06"),
    ("chapter07.md", "chapter07"),
    ("chapter08.md", "chapter08"),
    ("chapter09.md", "chapter09"),
    ("chapter10.md", "chapter10"),
    ("chapter11.md", "chapter11"),
    ("chapter12.md", "chapter12"),
]

# Sidebar grouping: front matter, then the three parts of the book.
FRONT = {"introduction"}
PARTS = [
    ("Part I \u00b7 Models and Workloads", 1, 3),
    ("Part II \u00b7 Chips and Systems", 4, 7),
    ("Part III \u00b7 Inference and Training Systems", 8, 12),
]

SPECIAL_LABELS = {"introduction": "Preface"}

# --------------------------------------------------------------------------
# Markdown parsing
# --------------------------------------------------------------------------

MARKDOWN = (
    MarkdownIt(
        "commonmark",
        {"html": False, "linkify": False, "typographer": False, "breaks": False},
    )
    .enable(["table", "strikethrough"])
    .use(footnote_plugin)
)

# Fenced code blocks: opening fence (optionally inside a blockquote) through the
# matching closing fence.
_FENCE_RE = re.compile(
    r"^[ \t]*(?:>[ \t]?)*(`{3,}|~{3,})[^\n]*\n(?:.*\n)*?[ \t]*(?:>[ \t]?)*\1[ \t]*(?=\n|$)",
    re.M,
)
# Inline code spans (one or more backticks).
_INLINE_CODE_RE = re.compile(r"(`+)(.+?)\1", re.S)

# An explicit anchor before a heading, e.g. ``<a id="sec:x"></a>`` + ``## Title``.
_ANCHOR_HEADING_RE = re.compile(
    r'<a id="([^"]+)"></a>[ \t]*\n+(#{1,6} [^\n]+)$', re.M
)
# Any remaining stray anchors are dropped.
_ANCHOR_LEFTOVER_RE = re.compile(r'<a id="[^"]*"></a>\s*')

# Pandoc attribute blocks that carry classes or key=value options, e.g.
# ``{.unnumbered}`` or ``{height=55%}``. Explicit ids (``{#...}``) are kept so
# they can be lifted onto the heading.
_PANDOC_ATTR_RE = re.compile(
    r"[ \t]*\{(?:\s*\.[A-Za-z0-9_-]+|\s*[A-Za-z0-9_-]+=[^{}]*)+[ \t]*\}"
)

# Display math first, then inline math with guards that keep currency like
# "$80 to $60" or "S$100" from being mistaken for math.
_DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$", re.S)
_INLINE_MATH_RE = re.compile(
    r"(?<![A-Za-z0-9\\$])\$(?![ \t\d$])([^$\n]+?)(?<![ \t\\])\$(?![A-Za-z0-9])"
)

_SENTINEL_L = "\ue000"
_SENTINEL_R = "\ue001"


def _slugify(text: str) -> str:
    slug = text.strip().lower()
    slug = re.sub(r"[^\w\s-]", "", slug)
    slug = re.sub(r"[\s_]+", "-", slug).strip("-")
    return slug or "section"


def _protect_code(text: str, store: list[str]) -> str:
    """Replace fenced blocks and inline code with inert sentinels."""

    def stash(match: re.Match) -> str:
        store.append(match.group(0))
        return f"{_SENTINEL_L}C{len(store) - 1}{_SENTINEL_R}"

    text = _FENCE_RE.sub(stash, text)
    return _INLINE_CODE_RE.sub(stash, text)


def _preprocess(text: str) -> str:
    """Normalise the source, leaving the Markdown parser a clean job."""
    text = _ANCHOR_HEADING_RE.sub(
        lambda m: f"{m.group(2).rstrip()} {{#{m.group(1)}}}", text
    )
    text = _ANCHOR_LEFTOVER_RE.sub("", text)

    codes: list[str] = []
    text = _protect_code(text, codes)

    math: list[tuple[str, str]] = []

    def stash_math(kind: str, body: str) -> str:
        math.append((kind, body))
        return f"{_SENTINEL_L}{'D' if kind == 'display' else 'I'}{len(math) - 1}{_SENTINEL_R}"

    text = _DISPLAY_MATH_RE.sub(lambda m: stash_math("display", m.group(1)), text)
    text = _INLINE_MATH_RE.sub(lambda m: stash_math("inline", m.group(1)), text)
    text = _PANDOC_ATTR_RE.sub("", text)

    # Restore code verbatim so the parser sees the original blocks.
    text = re.sub(
        rf"{_SENTINEL_L}C(\d+){_SENTINEL_R}",
        lambda m: codes[int(m.group(1))],
        text,
    )

    _preprocess.math = math  # type: ignore[attr-defined]
    return text


# Compiling TeX to MathML is done once per distinct formula and memoised.
_MATH_CACHE: dict[tuple[bool, str], str] = {}
# Formulas the compiler rejected (they fall back to their TeX source).
_MATH_FAILURES: list[str] = []


def _node() -> str:
    exe = shutil.which("node")
    if not exe:
        raise SystemExit(
            "Node.js is required to compile math. Install it and put `node` "
            "on your PATH."
        )
    return exe


def _compile_math(entries: list[tuple[str, str]]) -> list[str]:
    """Compile ``(kind, tex)`` entries to native MathML via the Node compiler."""
    pending = [
        (kind, tex)
        for kind, tex in entries
        if (kind == "display", tex) not in _MATH_CACHE
    ]
    if pending:
        payload = json.dumps(
            {"items": [{"tex": tex, "block": kind == "display"} for kind, tex in pending]}
        )
        proc = subprocess.run(
            [_node(), str(TOOLS / "mathml.mjs")],
            input=payload,
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=str(TOOLS),
        )
        if proc.returncode != 0:
            raise SystemExit(f"math compiler failed:\n{proc.stderr.strip()}")
        data = json.loads(proc.stdout)
        for (kind, tex), out in zip(pending, data["html"]):
            _MATH_CACHE[(kind == "display", tex)] = out
        _MATH_FAILURES.extend(data.get("failed", []))
    return [_MATH_CACHE[(kind == "display", tex)] for kind, tex in entries]


def _restore_math(html_text: str, compiled: list[str]) -> str:
    def display(match: re.Match) -> str:
        return f'<div class="math math-display">{compiled[int(match.group(1))]}</div>'

    def inline(match: re.Match) -> str:
        return f'<span class="math math-inline">{compiled[int(match.group(1))]}</span>'

    html_text = re.sub(
        rf"<p>\s*{_SENTINEL_L}D(\d+){_SENTINEL_R}\s*</p>", display, html_text
    )
    html_text = re.sub(rf"{_SENTINEL_L}D(\d+){_SENTINEL_R}", display, html_text)
    html_text = re.sub(rf"{_SENTINEL_L}I(\d+){_SENTINEL_R}", inline, html_text)
    return html_text


# --------------------------------------------------------------------------
# HTML post-processing
# --------------------------------------------------------------------------

_HEADING_RE = re.compile(r"<h([1-6])>(.*?)</h\1>", re.S)
_IMAGE_PARAGRAPH_RE = re.compile(r"<p>\s*(?P<img><img\b[^>]*?/?>)\s*</p>")
_IMG_ALT_RE = re.compile(r'\balt="([^"]*)"')
_IMG_SRC_RE = re.compile(r'\bsrc="([^"]*)"')
_TABLE_RE = re.compile(r"<table>.*?</table>", re.S)
_FIGURE_CAPTION_RE = re.compile(r"^\s*Figure\s+([0-9]+)-([0-9]+)\b[\s:.]*")

_CALLOUT_CLASSES = (
    ("experiment", "callout-experiment"),
    ("example", "callout-example"),
    ("exercise", "callout-exercise"),
    ("case", "callout-case"),
)


def _attr_plain(caption: str) -> str:
    """Caption text for an ``alt`` attribute: math sentinels become plain LaTeX.

    Runs before math is restored to markup, so the value never contains an
    unescaped ``<`` or ``"`` that would break the attribute or the figure regex.
    """
    math = getattr(_preprocess, "math", [])

    def swap(match: re.Match) -> str:
        return html.escape(math[int(match.group(1))][1].strip(), quote=True)

    return re.sub(rf"{_SENTINEL_L}[DI](\d+){_SENTINEL_R}", swap, caption)


def _wrap_figures(html_text: str) -> str:
    def repl(match: re.Match) -> str:
        img = match.group("img")
        alt_match = _IMG_ALT_RE.search(img)
        if not alt_match or not alt_match.group(1).strip():
            return match.group(0)

        caption = alt_match.group(1)
        # Point at the converted SVG and make the image clickable for zooming.
        src = _IMG_SRC_RE.search(img)
        src = src.group(1) if src else ""
        src = src.replace("/images/", "/figures/").replace("images/", "figures/")
        src = re.sub(r"\.pdf$", ".svg", src)

        fig_id = ""
        label_html = ""
        cap_match = _FIGURE_CAPTION_RE.match(caption)
        if cap_match:
            fig_id = f' id="figure-{cap_match.group(1)}-{cap_match.group(2)}"'
            label = f"Figure {cap_match.group(1)}-{cap_match.group(2)}"
            label_html = f'<span class="fig-label">{label}</span>'
            caption = caption[cap_match.end():]
        return (
            f'<figure class="book-figure"{fig_id}>'
            f'<img src="{src}" alt="{_attr_plain(alt_match.group(1))}" '
            f'loading="lazy" class="fig-zoom" />'
            f'<figcaption>{label_html}{caption}</figcaption>'
            "</figure>"
        )

    return _IMAGE_PARAGRAPH_RE.sub(repl, html_text)


def _style_blockquotes(html_text: str) -> str:
    def repl(match: re.Match) -> str:
        snippet = html_text[match.end() : match.end() + 240]
        heading = re.match(r"\s*<p>\s*<strong>(.{0,80})", snippet, re.S)
        cls = "callout"
        if heading:
            label = heading.group(1).lower()
            for keyword, extra in _CALLOUT_CLASSES:
                if label.startswith(keyword):
                    cls = f"callout {extra}"
                    break
        return f'<blockquote class="{cls}">'

    return re.sub(r"<blockquote>", repl, html_text)


def _wrap_tables(html_text: str) -> str:
    return _TABLE_RE.sub(lambda m: f'<div class="table-wrap">{m.group(0)}</div>', html_text)


def _annotate_headings(html_text: str) -> tuple[str, list[dict]]:
    """Give headings stable ids/anchors and collect the on-page outline."""
    outline: list[dict] = []
    used: dict[str, int] = {}

    def repl(match: re.Match) -> str:
        level = int(match.group(1))
        inner = match.group(2)
        # Lift an explicit id if the source attached one.
        explicit = re.search(r"\{#([^}]+)\}", inner)
        inner = re.sub(r"\s*\{#[^}]+\}", "", inner)
        plain = re.sub(r'<span class="math math-inline">.*?</span>', " ", inner)
        plain = html.unescape(re.sub(r"<[^>]+>", "", plain)).strip()
        slug = _slugify(explicit.group(1) if explicit else plain)
        if not explicit:
            if slug in used:
                used[slug] += 1
                slug = f"{slug}-{used[slug]}"
            else:
                used[slug] = 0
        if level in (2, 3):
            outline.append({"level": level, "id": slug, "text": plain})
        anchor = (
            f'<a class="heading-anchor" href="#{slug}" '
            f'aria-label="Link to this section">#</a>'
        )
        return f'<h{level} id="{slug}">{inner}{anchor}</h{level}>'

    return _HEADING_RE.sub(repl, html_text), outline


def render_document(source: str) -> tuple[str, list[dict]]:
    """Render one Markdown file to an HTML body fragment plus its outline."""
    body = MARKDOWN.render(_preprocess(source))
    body = _wrap_figures(body)
    compiled = _compile_math(getattr(_preprocess, "math", []))
    body = _restore_math(body, compiled)
    body = _wrap_tables(body)
    body = _style_blockquotes(body)
    body, outline = _annotate_headings(body)
    return body, outline


def first_heading(source: str, level: int = 1) -> str:
    match = re.search(rf"^#{{{level}}} (.+)$", source, re.M)
    if not match:
        return ""
    return re.sub(r"\s*\{[^}]*\}\s*$", "", match.group(1)).strip()


# --------------------------------------------------------------------------
# Page shell
# --------------------------------------------------------------------------

THEME_KEY = "aiinfra-theme"


def _nav_items(pages: list[dict]) -> list[dict]:
    """Build the sidebar entries in reading order, grouped by book part."""
    items: list[dict] = []
    for page in pages:
        slug = page["slug"]
        if slug in FRONT:
            items.append({"kind": "front", "href": f"{slug}.html",
                          "title": SPECIAL_LABELS.get(slug, page["title"])})
        else:
            num = int(slug.replace("chapter", ""))
            items.append({"kind": "chapter", "href": f"{slug}.html",
                          "title": page["title"], "num": num})
    return items


def _grouped_nav(nav: list[dict]) -> list[dict]:
    """Return the navigation as a flat list of parts/links for rendering."""
    # Front matter (the preface) leads the list, ahead of the parts.
    grouped: list[dict] = [item for item in nav if item["kind"] == "front"]
    for item in nav:
        if item["kind"] == "front":
            continue
        for title, lo, hi in PARTS:
            if item["num"] == lo:
                grouped.append({"kind": "part", "title": title})
        grouped.append(item)
    return grouped


def _sidebar(current: str, nav: list[dict]) -> str:
    parts = []
    for item in _grouped_nav(nav):
        if item["kind"] == "part":
            parts.append(f'<p class="sidebar-part">{html.escape(item["title"])}</p>')
            continue
        slug = item["href"][: -len(".html")]
        cls = "sidebar-link" + (" is-active" if slug == current else "")
        if item["kind"] == "chapter":
            body = (
                f'<span class="sidebar-num">Chapter {item["num"]}</span>'
                f'<span class="sidebar-title">{html.escape(item["title"])}</span>'
            )
        else:
            body = f'<span class="sidebar-title">{html.escape(item["title"])}</span>'
        parts.append(f'<a class="{cls}" href="{item["href"]}">{body}</a>')
    return "\n".join(parts)


def _toc_panel(outline: list[dict]) -> str:
    if not outline:
        return '<p class="toc-empty">\u2014</p>'
    links = []
    for item in outline:
        cls = "toc-link" + (" toc-link-sub" if item["level"] == 3 else "")
        links.append(
            f'<a class="{cls}" href="#{item["id"]}">{html.escape(item["text"])}</a>'
        )
    return "\n".join(links)


def _footer() -> str:
    return (
        '<footer class="site-footer">'
        f"<p>&ldquo;{SITE_TITLE}: {SITE_SUBTITLE}&rdquo; by {SITE_AUTHOR}. "
        f'Content &amp; figures from <a href="{REPO_URL}">{REPO_LABEL}</a>, '
        f'licensed under the <a href="LICENSE">{LICENSE_NAME}</a> '
        f"(&copy; 2026 {SITE_AUTHOR}).</p>"
        "<p>Static site generated from the book's Markdown sources &mdash; "
        "figures are standalone SVG, math is pre-compiled to MathML. "
        "The site code (builder, styles, scripts) is released under the "
        f'<a href="LICENSE-MIT">{CODE_LICENSE_NAME}</a>.</p>'
        "</footer>"
    )


def page_html(*, current: str, title: str, body: str, outline: list[dict],
              nav: list[dict], prev: dict | None, next_: dict | None) -> str:
    pager = []
    if prev:
        pager.append(
            f'<a class="pager-link pager-prev" href="{prev["href"]}">'
            f'<span class="pager-label">Previous</span>'
            f'<span class="pager-title">{html.escape(prev["label"])}</span></a>'
        )
    if next_:
        pager.append(
            f'<a class="pager-link pager-next" href="{next_["href"]}">'
            f'<span class="pager-label">Next</span>'
            f'<span class="pager-title">{html.escape(next_["label"])}</span></a>'
        )
    pager_html = f'<nav class="pager">{"".join(pager)}</nav>' if pager else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)} &middot; {SITE_TITLE}</title>
<meta name="description" content="{html.escape(SITE_TITLE + ': ' + SITE_SUBTITLE)}" />
<meta name="color-scheme" content="light dark" />
<meta name="theme-color" content="#b45309" />
<link rel="icon" href="assets/logo.svg" type="image/svg+xml" />
<script>try{{var t=localStorage.getItem('{THEME_KEY}');if(t==='dark'||t==='light'){{document.documentElement.setAttribute('data-theme',t);}}}}catch(e){{}}</script>
<link rel="stylesheet" href="assets/book.css" />
</head>
<body>
<a class="skip-link" href="#main">Skip to content</a>
<header class="topbar">
  <button class="icon-button nav-toggle" type="button" aria-label="Toggle navigation" aria-expanded="false">
    <span></span><span></span><span></span>
  </button>
  <a class="brand" href="index.html">
    <img class="brand-logo" src="assets/logo.svg" alt="" width="28" height="28" />
    <span class="brand-text">{SITE_TITLE}</span>
  </a>
  <div class="topbar-actions">
    <a class="topbar-link" href="{PDF_URL}" rel="noopener">PDF</a>
    <a class="topbar-link" href="{REPO_URL}" rel="noopener">Source</a>
    <button class="icon-button theme-toggle" type="button" aria-label="Toggle dark mode">
      <span class="theme-icon-light">&#9788;</span><span class="theme-icon-dark">&#9789;</span>
    </button>
  </div>
</header>
<div class="layout">
  <aside class="sidebar" aria-label="Book navigation">
    <p class="sidebar-heading">Contents</p>
    <nav class="sidebar-nav">
{_sidebar(current, nav)}
    </nav>
  </aside>
  <main id="main" class="content">
    <article class="book">
{body}
    </article>
{pager_html}
{_footer()}
  </main>
  <aside class="toc" aria-label="On this page">
    <p class="toc-heading">On this page</p>
    <nav class="toc-nav">
{_toc_panel(outline)}
    </nav>
  </aside>
</div>
<div class="lightbox" id="lightbox" hidden>
  <button class="lightbox-close" type="button" aria-label="Close">&times;</button>
  <img class="lightbox-img" src="" alt="" />
</div>
<script defer src="assets/book.js"></script>
</body>
</html>
"""


def nav_label(page: dict) -> str:
    slug = page["slug"]
    if slug in SPECIAL_LABELS:
        return SPECIAL_LABELS[slug]
    return f"Chapter {int(slug.replace('chapter', ''))} \u00b7 {page['title']}"


def index_html(pages: list[dict], nav: list[dict]) -> str:
    contents = []
    for page in pages:
        slug = page["slug"]
        label = nav_label(page)
        sections = "".join(
            f'<li><a href="{slug}.html#{item["id"]}">{html.escape(item["text"])}</a></li>'
            for item in page["outline"]
            if item["level"] == 2
        )
        contents.append(
            '<section class="toc-section">'
            f'<h3><a href="{slug}.html">{html.escape(label)}</a></h3>'
            f'<ul class="toc-section-list">{sections}</ul>'
            "</section>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{SITE_TITLE} &middot; {SITE_SUBTITLE}</title>
<meta name="description" content="{html.escape('An open-source book: ' + SITE_TITLE + '. ' + SITE_SUBTITLE)}" />
<meta name="color-scheme" content="light dark" />
<meta name="theme-color" content="#b45309" />
<link rel="icon" href="assets/logo.svg" type="image/svg+xml" />
<script>try{{var t=localStorage.getItem('{THEME_KEY}');if(t==='dark'||t==='light'){{document.documentElement.setAttribute('data-theme',t);}}}}catch(e){{}}</script>
<link rel="stylesheet" href="assets/book.css" />
</head>
<body class="home">
<a class="skip-link" href="#main">Skip to content</a>
<header class="topbar">
  <a class="brand" href="index.html">
    <img class="brand-logo" src="assets/logo.svg" alt="" width="28" height="28" />
    <span class="brand-text">{SITE_TITLE}</span>
  </a>
  <div class="topbar-actions">
    <a class="topbar-link" href="{PDF_URL}" rel="noopener">PDF</a>
    <a class="topbar-link" href="{REPO_URL}" rel="noopener">Source</a>
    <button class="icon-button theme-toggle" type="button" aria-label="Toggle dark mode">
      <span class="theme-icon-light">&#9788;</span><span class="theme-icon-dark">&#9789;</span>
    </button>
  </div>
</header>
<main id="main" class="home-main">
  <section class="hero">
    <p class="hero-eyebrow">Open-source book</p>
    <h1 class="hero-title">{SITE_TITLE}</h1>
    <p class="hero-subtitle">{SITE_SUBTITLE}</p>
    <p class="hero-author">by {SITE_AUTHOR}</p>
    <p class="hero-formula"><code>{HERO_LINE}</code></p>
    <div class="hero-actions">
      <a class="button button-primary" href="introduction.html">Start reading</a>
      <a class="button" href="{PDF_URL}" rel="noopener">Download PDF</a>
      <a class="button" href="{REPO_URL}" rel="noopener">View source</a>
    </div>
  </section>
  <section class="home-contents">
    <h2>Contents</h2>
    <div class="toc-grid">
{"".join(contents)}
    </div>
  </section>
{_footer()}
</main>
<script defer src="assets/book.js"></script>
</body>
</html>
"""


# --------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------

def main() -> int:
    pages: list[dict] = []
    for filename, slug in BOOK:
        path = CONTENT / filename
        if not path.exists():
            print(f"  ! missing source: {path}")
            continue
        source = path.read_text(encoding="utf-8")
        body, outline = render_document(source)
        title = first_heading(source) or SPECIAL_LABELS.get(slug, slug)
        pages.append({"slug": slug, "title": title, "body": body, "outline": outline})
        print(f"  \u00b7 {slug:14s} {len(body):>8,d} bytes  {len(outline):>3d} sections")

    nav = _nav_items(pages)
    for i, page in enumerate(pages):
        prev = pages[i - 1] if i > 0 else None
        next_ = pages[i + 1] if i + 1 < len(pages) else None
        prev_link = (
            {"href": f"{prev['slug']}.html", "label": nav_label(prev)} if prev else None
        )
        next_link = (
            {"href": f"{next_['slug']}.html", "label": nav_label(next_)} if next_ else None
        )
        out = page_html(
            current=page["slug"], title=page["title"], body=page["body"],
            outline=page["outline"], nav=nav, prev=prev_link, next_=next_link,
        )
        (ROOT / f"{page['slug']}.html").write_text(out, encoding="utf-8")

    (ROOT / "index.html").write_text(index_html(pages, nav), encoding="utf-8")
    total = sum(len(p["outline"]) for p in pages)
    print(f"  \u00b7 index.html  ({len(pages)} pages, {total} sections)")
    if _MATH_FAILURES:
        unique = sorted(set(_MATH_FAILURES))
        print(f"  ! {len(unique)} formula(s) kept their TeX source (compiler unsupported):")
        for tex in unique:
            print(f"      {tex[:110]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
