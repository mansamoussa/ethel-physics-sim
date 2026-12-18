/**
 * Sandbox for the direct-JavaScript baseline (RQ2 only).
 *
 * The document is model-written code, so it runs in an iframe with
 * `sandbox="allow-scripts"` and **without** `allow-same-origin`. Omitting the
 * latter puts the frame in an opaque origin: it cannot read the parent
 * document, cookies, or storage, and same-origin requests back to the API
 * fail. Adding `allow-same-origin` alongside `allow-scripts` would let the
 * frame remove its own sandbox attribute, which defeats the whole thing.
 *
 * Runtime errors are reported out via postMessage. That channel is what
 * produces the render-success-rate metric.
 */

import { useEffect, useMemo, useRef, useState } from 'react'

/** Injected ahead of the model's code to capture failures it does not handle. */
const ERROR_SHIM = `<script>
(function () {
  var report = function (kind, message) {
    try { parent.postMessage({ __simSandbox: true, kind: kind, message: String(message) }, '*') } catch (e) {}
  };
  window.addEventListener('error', function (e) { report('error', e.message || e.error) });
  window.addEventListener('unhandledrejection', function (e) { report('rejection', e.reason) });
  var ready = false;
  var poll = setInterval(function () {
    if (window.__simReady && !ready) {
      ready = true;
      clearInterval(poll);
      report('ready', 'ok');
    }
  }, 100);
  // A slow start is reported, but the watch goes on: a frame off screen or in
  // a background tab gets no animation frames, so a scene that sets
  // __simReady in its render loop starts only once it is scrolled to.
  setTimeout(function () { if (!ready) report('timeout', 'no __simReady after 15s') }, 15000);
  setTimeout(function () { clearInterval(poll) }, 600000);
})();
</script>`

/**
 * Import map for the two module specifiers the JS prompt promises. Pinned to
 * the same major versions the JSON renderer uses, so neither strategy gets an
 * advantage from a different engine build.
 */
const IMPORT_MAP = `<script type="importmap">
{"imports":{
  "three":"https://esm.sh/three@0.169.0",
  "three/":"https://esm.sh/three@0.169.0/",
  "rapier":"https://esm.sh/@dimforge/rapier3d-compat@0.14.0"
}}
</script>`

export interface SandboxStatus {
  ready: boolean
  errors: string[]
  /** Not ready 15 s after loading. Not an error: it clears once the scene starts. */
  slow?: boolean
}

export function JsSandbox({
  html,
  height = 420,
  onStatus,
}: {
  html: string
  height?: number | string
  onStatus?: (status: SandboxStatus) => void
}) {
  const frameRef = useRef<HTMLIFrameElement>(null)
  const [status, setStatus] = useState<SandboxStatus>({ ready: false, errors: [] })

  const document = useMemo(() => {
    // The shim must run before the model's code so it can catch a failure in
    // the very first script.
    const head = `${IMPORT_MAP}\n${ERROR_SHIM}`
    if (html.includes('<head>')) return html.replace('<head>', `<head>${head}`)
    if (html.includes('<html>')) return html.replace('<html>', `<html><head>${head}</head>`)
    return `${head}\n${html}`
  }, [html])

  useEffect(() => {
    const onMessage = (event: MessageEvent) => {
      // A sandboxed frame has an opaque origin, so identify it by its
      // contentWindow rather than by origin.
      if (event.source !== frameRef.current?.contentWindow) return
      const data = event.data
      if (!data || data.__simSandbox !== true) return

      setStatus((previous) => {
        const next: SandboxStatus =
          data.kind === 'ready'
            ? { ...previous, ready: true, slow: false }
            : data.kind === 'timeout'
              ? { ...previous, slow: !previous.ready }
              : { ...previous, errors: [...previous.errors, `${data.kind}: ${data.message}`] }
        onStatus?.(next)
        return next
      })
    }

    window.addEventListener('message', onMessage)
    return () => window.removeEventListener('message', onMessage)
  }, [onStatus])

  return (
    <div className="js-sandbox" style={{ height }}>
      <iframe
        ref={frameRef}
        title="Generated simulation (sandboxed)"
        sandbox="allow-scripts"
        srcDoc={document}
        style={{ width: '100%', height: '100%', border: 0 }}
      />
      {status.slow && !status.ready && status.errors.length === 0 && (
        <div className="sandbox-errors sandbox-slow">
          Not started after 15 s. It may still be loading, or paused by the browser while it
          was off screen; it starts when it is visible.
        </div>
      )}
      {status.errors.length > 0 && (
        <div className="sandbox-errors">
          <strong>Runtime errors</strong>
          <ul>
            {status.errors.map((error, i) => (
              <li key={i}>{error}</li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}
