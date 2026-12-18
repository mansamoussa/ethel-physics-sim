/**
 * The four reference scenarios, side by side with the law each demonstrates.
 *
 * This is the renderer parity check made visible: every scenario here is
 * rendered by the same generic traversal that renders generated specs, so if
 * one of them stops matching its `web-physics-benchmarks` counterpart, the
 * problem is in the spec model rather than in a prompt.
 */

import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'

import { listExamples, type ExampleScenario } from '@/api/client'
import { SimulationRenderer } from '@/sim/SimulationRenderer'
import { Markdown } from '@/chat/Markdown'

export function Gallery() {
  const [scenarios, setScenarios] = useState<ExampleScenario[]>([])
  const [active, setActive] = useState(0)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    listExamples()
      .then((r) => setScenarios(r.scenarios))
      .catch((e: Error) => setError(e.message))
  }, [])

  if (error) {
    return (
      <div className="page">
        <p className="error">
          Could not load reference scenarios: {error}. Is the backend running on port 8000?
        </p>
      </div>
    )
  }

  if (scenarios.length === 0) return <div className="page">Loading…</div>

  const current = scenarios[active]

  return (
    <div className="page">
      <header className="topbar">
        <h1>Reference scenarios</h1>
        <p>Hand-authored specs — the renderer's parity targets</p>
        <Link to="/" className="topbar-link">
          Back to chat
        </Link>
      </header>

      <nav className="tabs">
        {scenarios.map((s, i) => (
          <button
            key={s.name}
            type="button"
            className={i === active ? 'active' : ''}
            onClick={() => setActive(i)}
          >
            {s.spec.title}
            <small>{s.law.replace(/_/g, ' ')}</small>
          </button>
        ))}
      </nav>

      <main className="gallery">
        <div className="gallery-explanation">
          <Markdown>{current.spec.explanation}</Markdown>
        </div>
        <SimulationRenderer key={current.name} spec={current.spec} height={520} />
      </main>
    </div>
  )
}
