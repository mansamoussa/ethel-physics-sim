/**
 * Maths extraction from `frontend/src/chat/Markdown.tsx`, runnable under node.
 *
 * A transcription, like `integrators.mjs` and `curvature.mjs`, and for the same
 * reason: the original is a React component. What is reproduced is the part
 * that actually broke — which delimiters are recognised, in what order, and
 * whether anything is left behind. KaTeX rendering and sanitising need a
 * browser and are not covered here.
 */

/** Mirrors `PATTERNS` in Markdown.tsx. */
export const PATTERNS = [
  { re: /\$\$([\s\S]+?)\$\$/g, displayMode: true },
  { re: /\\\[([\s\S]+?)\\\]/g, displayMode: true },
  {
    re: /\\begin\{(equation|align|alignat|gather|multline|split)\*?\}[\s\S]+?\\end\{\1\*?\}/g,
    displayMode: true,
    group: 0,
  },
  { re: /\\\(([\s\S]+?)\\\)/g, displayMode: false },
  { re: /(?<![\\$])\$(?!\$)([^\n$]+?)(?<!\\)\$(?!\$)/g, displayMode: false },
  {
    re: /(?<![\\$])\$(?!\$)([^$]*?\\[a-zA-Z]+[^$]*?)(?<!\\)\$(?!\$)/g,
    displayMode: true,
  },
]

export const token = (i) => `xKaTeXMathPlaceholder${i}x`

/** Mirrors `extractMath`. */
export function extractMath(source) {
  const spans = []
  let text = source
  for (const { re, displayMode, group = 1 } of PATTERNS) {
    text = text.replace(re, (match, ...rest) => {
      const tex = group === 0 ? match : rest[group - 1]
      spans.push({ tex, displayMode })
      return token(spans.length - 1)
    })
  }
  return { text, spans }
}
