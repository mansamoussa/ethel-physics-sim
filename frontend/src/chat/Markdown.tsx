/**
 * Markdown + LaTeX rendering for assistant messages.
 *
 * ethelapp uses MathJax; KaTeX is used here because it renders synchronously,
 * which matters when a simulation card mounts directly beneath the text.
 *
 * The output is sanitised before it reaches `dangerouslySetInnerHTML`. The
 * markdown is model-generated, so it is untrusted input by definition.
 *
 * Order of operations
 * -------------------
 * Maths is lifted out *first*, markdown runs on what is left, and the rendered
 * maths is put back afterwards. The obvious arrangement — render maths, then
 * run markdown over the result — is what this replaced, and it is broken in
 * both directions:
 *
 *  - **Markdown chews KaTeX's output.** KaTeX emits MathML that carries the
 *    original TeX in an `<annotation>` element, for screen readers and for
 *    copy-paste. With `breaks: true` a display formula written across several
 *    lines — which is how a model normally writes one — has `<br>` spliced
 *    into the middle of that annotation. The element stops being well formed,
 *    the sanitiser drops the tag but keeps its text, and the raw
 *    `\frac{1}{r^{\gamma-1}}` appears on screen next to the formula it is
 *    supposed to be behind.
 *  - **Markdown chews the TeX.** A formula indented four spaces becomes a code
 *    block, and `_` and `*` inside a formula become emphasis.
 *
 * With the extraction order reversed, marked never sees TeX and never sees
 * KaTeX's HTML, so neither can happen.
 */

import { useMemo } from 'react'
import { marked } from 'marked'
import DOMPurify from 'dompurify'
import katex from 'katex'
import 'katex/dist/katex.min.css'

type MathSpan = { tex: string; displayMode: boolean }

/**
 * Every way a model writes maths, in the order they must be taken.
 *
 * `group: 0` keeps the whole match rather than the inside — LaTeX environments
 * have to reach KaTeX with their `\begin{…}` intact, because that is what
 * selects the layout.
 *
 * Only `$$…$$` and `$…$` were recognised before, so a model that reached for
 * `\[…\]` or `\begin{equation}` — which they do, unprompted — had its formula
 * shown as literal brackets around literal TeX.
 */
const PATTERNS: { re: RegExp; displayMode: boolean; group?: number }[] = [
  { re: /\$\$([\s\S]+?)\$\$/g, displayMode: true },
  { re: /\\\[([\s\S]+?)\\\]/g, displayMode: true },
  // KaTeX renders these environments itself, so hand it the whole thing.
  {
    re: /\\begin\{(equation|align|alignat|gather|multline|split)\*?\}[\s\S]+?\\end\{\1\*?\}/g,
    displayMode: true,
    group: 0,
  },
  { re: /\\\(([\s\S]+?)\\\)/g, displayMode: false },
  // A single `$` pair on one line. `(?<![\\$])` keeps an escaped `\$12` a
  // dollar sign rather than the start of a formula.
  { re: /(?<![\\$])\$(?!\$)([^\n$]+?)(?<!\\)\$(?!\$)/g, displayMode: false },
  // A single `$` pair spanning lines — a model reaching for display maths and
  // typing one dollar instead of two. Ordinary inline maths has already been
  // taken above, so what is left has to earn the match by containing a TeX
  // command: without that test, two prices in the same paragraph pair up and
  // the text between them disappears into a formula.
  {
    re: /(?<![\\$])\$(?!\$)([^$]*?\\[a-zA-Z]+[^$]*?)(?<!\\)\$(?!\$)/g,
    displayMode: true,
  },
]

/**
 * A placeholder marked will not touch.
 *
 * Letters and digits only: anything with punctuation risks being read as
 * emphasis, a link, or an entity, and the whole point is that this survives
 * markdown byte for byte.
 */
const token = (i: number) => `xKaTeXMathPlaceholder${i}x`

function extractMath(source: string): { text: string; spans: MathSpan[] } {
  const spans: MathSpan[] = []
  let text = source
  for (const { re, displayMode, group = 1 } of PATTERNS) {
    text = text.replace(re, (match: string, ...rest: unknown[]) => {
      const tex = group === 0 ? match : (rest[group - 1] as string)
      spans.push({ tex, displayMode })
      return token(spans.length - 1)
    })
  }
  return { text, spans }
}

function renderSpan(span: MathSpan): string {
  try {
    return katex.renderToString(span.tex.trim(), {
      displayMode: span.displayMode,
      throwOnError: false,
    })
  } catch {
    // Unrenderable maths is shown as the author wrote it rather than dropped:
    // a student can still read the TeX, and a blank is a lie.
    const fence = span.displayMode ? '$$' : '$'
    return `${fence}${escapeHtml(span.tex)}${fence}`
  }
}

function escapeHtml(value: string): string {
  return value
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
}

export function Markdown({ children }: { children: string }) {
  const html = useMemo(() => {
    const { text, spans } = extractMath(children ?? '')
    let parsed = marked.parse(text, { async: false, breaks: true }) as string

    spans.forEach((span, i) => {
      const rendered = renderSpan(span)
      const placeholder = token(i)
      // A display formula alone in a paragraph replaces the paragraph. Left
      // inside it, a block-level `katex-display` sits in a `<p>`, which
      // browsers recover from by splitting the paragraph and which puts stray
      // empty paragraphs either side of every formula.
      const ownParagraph = new RegExp(`<p>\\s*${placeholder}\\s*</p>`, 'g')
      if (span.displayMode) parsed = parsed.replace(ownParagraph, rendered)
      parsed = parsed.split(placeholder).join(rendered)
    })

    return DOMPurify.sanitize(parsed, {
      // KaTeX emits MathML alongside its HTML fallback.
      USE_PROFILES: { html: true, mathMl: true, svg: true },
      // `semantics` and `annotation` are on DOMPurify's MathML *disallowed*
      // list, so without this the wrapper is stripped. They hold the TeX
      // source KaTeX keeps for assistive technology, and KaTeX's own CSS
      // clips them out of sight.
      //
      // `annotation-xml` is deliberately not added. That is the element behind
      // the classic MathML mutation-XSS — it can declare `encoding="text/html"`
      // and get re-parsed in the HTML namespace — and KaTeX never emits one.
      ADD_TAGS: ['semantics', 'annotation'],
      ADD_ATTR: ['encoding'],
    })
  }, [children])

  return <div className="markdown" dangerouslySetInnerHTML={{ __html: html }} />
}
