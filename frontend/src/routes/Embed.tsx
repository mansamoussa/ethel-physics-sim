/**
 * Headless render target for the evaluation harness.
 *
 *   /embed?scenario=inclined_plane     load a reference spec from the backend
 *   /embed?spec=<base64-json>          load a generated spec directly
 *   /embed?diagram=<base64-json>       draw a 2D diagram; the harness reads
 *                                      `window.__diagramReadouts`
 *
 * Playwright drives this route: it waits for `window.__simReady`, lets the
 * physics run, then reads `window.__simReadouts` and compares against
 * `window.__simPrediction`. See `eval/score_render.py` and
 * `eval/score_physics.py`.
 *
 * Built alongside the renderer rather than retrofitted — a measurement seam
 * added after the fact is how eval harnesses end up scraping the DOM.
 */

import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'

import { getExample } from '@/api/client'
import type { SimulationSpec } from '@/types/spec'
import { SimulationRenderer } from '@/sim/SimulationRenderer'
import { DiagramRenderer } from '@/diagram/DiagramRenderer'
import type { DiagramSpec } from '@/types/diagram'

/**
 * Decode a URL-safe base64 spec.
 *
 * URL-safe, not standard: standard base64's `+` is decoded as a space by every
 * query-string parser, which corrupts the payload before `atob` ever sees it.
 * Specs containing `μ`, `°` or `θ` — i.e. most of them — hit this constantly.
 * `eval/score_render.py` encodes with `base64.urlsafe_b64encode` to match.
 */
function decodeSpec<T = SimulationSpec>(encoded: string): T {
  const base64 = encoded.replace(/-/g, '+').replace(/_/g, '/')
  const binary = atob(base64)
  const bytes = Uint8Array.from(binary, (c) => c.charCodeAt(0))
  return JSON.parse(new TextDecoder().decode(bytes)) as T
}

export function Embed() {
  const [params] = useSearchParams()
  const [spec, setSpec] = useState<SimulationSpec | null>(null)
  const [diagram, setDiagram] = useState<DiagramSpec | null>(null)
  const [error, setError] = useState<string | null>(null)

  const scenario = params.get('scenario')
  const encoded = params.get('spec')
  const encodedDiagram = params.get('diagram')
  const showControls = params.get('controls') !== '0'

  useEffect(() => {
    window.__simErrors = []
    const record = (message: string) => {
      window.__simErrors = [...(window.__simErrors ?? []), message]
    }
    const onError = (e: ErrorEvent) => record(e.message)
    const onRejection = (e: PromiseRejectionEvent) => record(String(e.reason))
    window.addEventListener('error', onError)
    window.addEventListener('unhandledrejection', onRejection)
    return () => {
      window.removeEventListener('error', onError)
      window.removeEventListener('unhandledrejection', onRejection)
    }
  }, [])

  useEffect(() => {
    let cancelled = false
    setError(null)

    if (encodedDiagram) {
      try {
        setDiagram(decodeSpec<DiagramSpec>(encodedDiagram))
      } catch (e) {
        setError(e instanceof Error ? e.message : 'could not decode diagram')
      }
      return
    }

    if (encoded) {
      try {
        setSpec(decodeSpec(encoded))
      } catch (e) {
        setError(e instanceof Error ? e.message : 'could not decode spec')
      }
      return
    }

    if (scenario) {
      getExample(scenario)
        .then((s) => {
          if (!cancelled) setSpec(s)
        })
        .catch((e: Error) => {
          if (!cancelled) setError(e.message)
        })
      return () => {
        cancelled = true
      }
    }

    setError('pass ?scenario=<name> or ?spec=<base64-json>')
  }, [scenario, encoded, encodedDiagram])

  if (error) {
    // The harness distinguishes "could not load" from "loaded and crashed";
    // a data-attribute is more robust to read than rendered text.
    return (
      <div data-sim-error={error} style={{ padding: 16, fontFamily: 'monospace' }}>
        {error}
      </div>
    )
  }

  if (diagram) {
    return (
      <div style={{ width: '100vw', height: '100vh' }} data-sim-title={diagram.title}>
        <DiagramRenderer spec={diagram} height="100vh" showControls={showControls} />
      </div>
    )
  }

  if (!spec) return <div style={{ padding: 16 }}>Loading…</div>

  return (
    <div style={{ width: '100vw', height: '100vh' }} data-sim-title={spec.title}>
      <SimulationRenderer spec={spec} height="100vh" showControls={showControls} />
    </div>
  )
}
