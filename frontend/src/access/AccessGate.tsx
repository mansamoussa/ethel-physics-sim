/**
 * The login screen for the deployed instance.
 *
 * Worth being explicit about what this is and is not. It is a convenience: it
 * asks for the key once and keeps it, so the rest of the app can assume a
 * credential is attached. It is *not* the security boundary — that is
 * `simchat/auth.py`, which rejects an unkeyed `POST /api/chat` whether or not
 * anything ever rendered this component. A gate that only hid the UI would
 * leave the endpoint that spends Azure quota open to `curl`.
 *
 * When no keys are configured on the server — local development, and the
 * Playwright eval harness — `auth_required` comes back false and this renders
 * its children directly. Nothing about running the project locally changes.
 */

import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from 'react'

import { getAccessKey, onAccessKeyChange, setAccessKey, clearAccessKey } from '@/api/access'
import { getSession, type Session } from '@/api/client'

export type SessionValue = Session & { signOut: () => void }

const SessionContext = createContext<SessionValue | null>(null)

/** The current session. Only valid inside `AccessGate`, which is the point —
 *  a component reading this cannot render before access has been settled. */
export function useSession(): SessionValue {
  const value = useContext(SessionContext)
  if (!value) throw new Error('useSession must be used inside <AccessGate>')
  return value
}

export function AccessGate({ children }: { children: ReactNode }) {
  const [session, setSession] = useState<Session | null>(null)
  const [unreachable, setUnreachable] = useState<string | null>(null)
  const [checking, setChecking] = useState(true)
  const [entry, setEntry] = useState('')

  const check = useCallback(async () => {
    setChecking(true)
    try {
      setSession(await getSession())
      setUnreachable(null)
    } catch (error) {
      setSession(null)
      setUnreachable(error instanceof Error ? error.message : 'Could not reach the server.')
    } finally {
      setChecking(false)
    }
  }, [])

  useEffect(() => {
    void check()
  }, [check])

  // Submitting the form only stores the key; this subscription is what
  // re-checks it. Routing both paths through one place means a 401 elsewhere in
  // the app (which clears the key) brings the gate back by the same mechanism,
  // with no second request racing the first.
  useEffect(() => onAccessKeyChange(() => void check()), [check])

  if (checking && !session) {
    return <div className="gate-status">Checking access…</div>
  }

  if (unreachable) {
    return (
      <div className="gate">
        <div className="gate-card">
          <h1>simchat</h1>
          <p className="gate-error">{unreachable}</p>
          <button type="button" onClick={() => void check()}>
            Try again
          </button>
        </div>
      </div>
    )
  }

  if (session && (!session.auth_required || session.authenticated)) {
    return (
      <SessionContext.Provider value={{ ...session, signOut: clearAccessKey }}>
        {children}
      </SessionContext.Provider>
    )
  }

  // A key is stored but the server did not accept it — rotated, or mistyped.
  const rejected = getAccessKey() !== null

  return (
    <div className="gate">
      <form
        className="gate-card"
        onSubmit={(e) => {
          e.preventDefault()
          const key = entry.trim()
          if (!key) return
          setEntry('')
          setAccessKey(key)
        }}
      >
        <h1>simchat</h1>
        <p className="gate-lede">
          AI-generated interactive physics simulations. This instance is private —
          enter the access key you were given.
        </p>
        <input
          type="password"
          value={entry}
          onChange={(e) => setEntry(e.target.value)}
          placeholder="Access key"
          aria-label="Access key"
          autoFocus
          autoComplete="off"
        />
        {rejected && <p className="gate-error">That key was not recognised.</p>}
        <button type="submit" disabled={!entry.trim() || checking}>
          {checking ? 'Checking…' : 'Enter'}
        </button>
      </form>
    </div>
  )
}
