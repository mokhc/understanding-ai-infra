// Compile TeX snippets to native MathML Core using the vendored @webc.site/math.
//
// Reads  { "items": [ { "tex": "...", "block": true|false }, ... ] }  on stdin
// Writes { "html":  [ "…" ], "failed": [ "…unsupported TeX…" ] }      to stdout
//
// Invoked by build_site.py so the generated site ships pre-compiled MathML and
// needs no client-side math library at runtime. Formulas the compiler cannot
// handle are reported in "failed" and fall back to their TeX source, so a
// single stubborn formula never breaks the build.
//
// The compiler is vendored as ./webc-math.mjs, so a rebuild needs only Node.js
// on PATH — no `npm install` and no network access.
import mathml from "./webc-math.mjs";

function fallback(tex) {
  const escaped = tex.replace(/[&<>"]/g, (c) => "&#" + c.charCodeAt(0) + ";");
  return `<code class="tex-fallback">${escaped}</code>`;
}

// Read a braced group starting at `i` (which must be "{"). Returns
// [content, indexAfterClosingBrace], or null when the braces do not balance.
function braced(source, i) {
  if (source[i] !== "{") return null;
  let depth = 0;
  for (let j = i; j < source.length; j++) {
    if (source[j] === "\\") {
      j++;
      continue;
    }
    if (source[j] === "{") depth++;
    else if (source[j] === "}" && --depth === 0) {
      return [source.slice(i + 1, j), j + 1];
    }
  }
  return null;
}

// \underbrace{BODY}_{LABEL} has no equivalent here, so rewrite it to
// \underset{LABEL}{BODY} (the label renders beneath the expression). The braces
// are matched by hand because the body and label may nest further groups.
function unbrace(source) {
  const tag = "\\underbrace";
  let out = "";
  let i = 0;
  for (;;) {
    const at = source.indexOf(tag, i);
    if (at < 0) return out + source.slice(i);
    out += source.slice(i, at);
    const body = braced(source, at + tag.length);
    if (!body) {
      out += tag;
      i = at + tag.length;
      continue;
    }
    let rest = body[1];
    let label = null;
    if (source[rest] === "_") {
      const sub = braced(source, rest + 1);
      if (sub) {
        label = sub[0];
        rest = sub[1];
      }
    }
    out += label === null ? `{${body[0]}}` : `\\underset{${label}}{${body[0]}}`;
    i = rest;
  }
}

// A few macros the compiler does not implement, rewritten to equivalents it
// does. The first group is generic; the second covers constructs that appear
// only in the AI Infrastructure book.
function normalize(tex) {
  return unbrace(tex)
    // Generic: \Vert and \| are the norm bars; the trailing {} keeps the
    // control word from swallowing a following letter; \binom expands to a
    // 2-row array.
    .replace(/\\Vert\b/g, "\\parallel{}")
    .replace(/\\\|/g, "\\parallel{}")
    .replace(/\\%/g, "%")
    .replace(
      /\\binom\{([^{}]*)\}\{([^{}]*)\}/g,
      (_, top, bottom) => `\\left(\\begin{array}{c}${top}\\\\${bottom}\\end{array}\\right)`
    )
    // Ceil/floor brackets have no macro here, so use the Unicode characters.
    // (The guard is a lookahead, not \b, because the macro is often followed
    // directly by a digit, as in \lceil0.95n\rceil.)
    .replace(/\\lceil(?![a-zA-Z])/g, "\u2308")
    .replace(/\\rceil(?![a-zA-Z])/g, "\u2309")
    .replace(/\\lfloor(?![a-zA-Z])/g, "\u230a")
    .replace(/\\rfloor(?![a-zA-Z])/g, "\u230b")
    // \big/\Big/\bigg/\Bigg are size hints only; the delimiters render without
    // them. (\b guards the bigcap/bigcup/... operator macros.)
    .replace(/\\(?:bigg|Bigg|big|Big)[lr]?\b/g, "")
    // Literal escaped characters. The lookbehind keeps the row-break-plus-column
    // sequences "\\&" (in aligned/array blocks) intact.
    .replace(/(?<!\\)\\&/g, "&")
    .replace(/(?<!\\)\\_/g, "\\text{_}")
    // \bmod as a spaced, upright operator.
    .replace(/\\bmod\b/g, "\\ \\mathrm{mod}\\ ")
    // \{ \} as stretchy delimiters.
    .replace(/\\\{([^{}]*)\\\}/g, "\\left\\{$1\\right\\}");
}

let input = "";
process.stdin.setEncoding("utf8");
process.stdin.on("data", (chunk) => {
  input += chunk;
});
process.stdin.on("end", () => {
  let items = [];
  try {
    items = JSON.parse(input || "{}").items || [];
  } catch (error) {
    process.stderr.write("invalid JSON input: " + error.message + "\n");
    process.exit(1);
  }
  const failed = [];
  const html = items.map((item) => {
    const tex = String(item.tex);
    try {
      return mathml(normalize(tex), Boolean(item.block));
    } catch (error) {
      failed.push(tex);
      return fallback(tex);
    }
  });
  process.stdout.write(JSON.stringify({ html, failed }));
});
