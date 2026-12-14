# Understanding AI Infrastructure

A dependency-free static reading site for **_AI Infrastructure: Quantitative Analysis and System Design_** by **Bojie Li**.

**Live site:** <https://mokhc.github.io/understanding-ai-infra/>

## About

This repository builds a self-contained HTML edition of the English book (`book-en`)
from the upstream project [`bojieli/ai-infra-book`](https://github.com/bojieli/ai-infra-book/tree/main/book-en).

The pages are plain `.html` files with no build step and no runtime framework —
open `index.html` directly, or serve the folder over any static host. The only
external runtime dependency is [KaTeX](https://katex.org/), loaded from a CDN to
typeset the book's mathematics in the browser; every figure is an inline SVG
committed in this repository.

- 14 HTML files: a home page plus 13 reading pages (Preface + Chapters 1–12, grouped into Parts I–III)
- 498 figures converted from the book's PDF figures to standalone SVG
- Light and dark themes, responsive layout, click-to-zoom figure lightbox
- Callouts (Experiment / Example / Exercise / Case), footnotes, scroll-spy table of contents, copy-code buttons and a chapter pager

## Repository layout

```
index.html            Home page (contents + download / source links)
introduction.html     Preface
chapter01.html …      Chapters 1–12
chapter12.html
assets/               book.css, book.js, logo.svg
content/              Markdown sources (preface + chapters)
figures/              SVG figures converted from the book's PDFs
build_site.py         Builder: content/*.md → static HTML
LICENSE               Apache-2.0 — book content & figures (© 2026 Bojie Li)
LICENSE-MIT           MIT — this site's code
```

## Building locally

Requirements: Python 3.11+.

```bash
python -m pip install markdown-it-py mdit-py-plugins
py -3.11 build_site.py
```

This regenerates the `*.html` pages from `content/*.md`. The figures in `figures/`
are already committed as SVG, so rebuilding the pages needs no extra tools.

To preview the result:

```bash
py -3.11 -m http.server
```

## Licenses

- **Book content, figures and upstream code** — [Apache License 2.0](LICENSE), Copyright © 2026 Bojie Li.
- **This website's code** (`build_site.py`, `assets/`, generated HTML) — [MIT License](LICENSE-MIT).

See [`LICENSE`](LICENSE) and [`LICENSE-MIT`](LICENSE-MIT) for the full texts.

## Credits

The book, its text and its figures are by **Bojie Li**
([`bojieli/ai-infra-book`](https://github.com/bojieli/ai-infra-book)) and are used here
under the Apache License 2.0. The static-site implementation is by
[mokhc](https://github.com/mokhc).
