/**
 * Key management, for the author only.
 *
 * Issue a key per person with a name and a request limit (or none), then
 * change the limit, revoke or delete it. The key itself is shown when it is
 * created and can be shown again later ("Show key"), since the server keeps it
 * encrypted under the author key. Keys issued before that, or under an earlier
 * author key, are replaced instead ("New key"). The name is what every request,
 * trace and grade records, which is how the logs show who did what.
 *
 * The page hides itself from anyone else, but that is courtesy: every admin
 * call is checked against the author key on the server.
 */

import { useCallback, useEffect, useState, type FormEvent } from 'react'
import { Link } from 'react-router-dom'

import { useSession } from '@/access/AccessGate'
import {
  createKey,
  deleteKey,
  listKeys,
  regenerateKey,
  showKey,
  updateKey,
  type AccessKeyEntry,
} from '@/api/client'

function formatDate(value: string | null): string {
  if (!value) return '—'
  const d = new Date(value)
  return Number.isNaN(d.getTime()) ? '—' : d.toLocaleString()
}

export function Admin() {
  const session = useSession()
  const [keys, setKeys] = useState<AccessKeyEntry[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [name, setName] = useState('')
  const [limit, setLimit] = useState('')
  const [note, setNote] = useState('')
  const [issued, setIssued] = useState<{ name: string; key: string; renewed?: boolean } | null>(null)
  const [copied, setCopied] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null)
  const [confirmRenew, setConfirmRenew] = useState<string | null>(null)
  const [limitDrafts, setLimitDrafts] = useState<Record<string, string>>({})

  const refresh = useCallback(async () => {
    try {
      setKeys((await listKeys()).keys)
      setError(null)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Could not load the keys.')
    }
  }, [])

  useEffect(() => {
    if (session.role === 'author') void refresh()
  }, [refresh, session.role])

  if (session.role !== 'author') {
    return (
      <div className="page">
        <header className="topbar">
          <h1>Access keys</h1>
          <Link to="/" className="topbar-link">Back to chat</Link>
        </header>
        <p className="error">This page requires the author key.</p>
      </div>
    )
  }

  async function run(action: () => Promise<unknown>) {
    try {
      await action()
      await refresh()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'The change was not saved.')
    }
  }

  async function onCreate(e: FormEvent) {
    e.preventDefault()
    const trimmed = name.trim()
    if (!trimmed) return
    const parsed = limit.trim() ? Number.parseInt(limit, 10) : null
    if (parsed !== null && (!Number.isFinite(parsed) || parsed < 1)) {
      setError('The limit must be a whole number of at least 1, or empty for unlimited.')
      return
    }
    await run(async () => {
      const created = await createKey({ name: trimmed, limit: parsed, note })
      setIssued({ name: created.entry.name, key: created.key })
      setCopied(false)
      setName('')
      setLimit('')
      setNote('')
    })
  }

  async function copyIssued() {
    if (!issued) return
    try {
      await navigator.clipboard.writeText(issued.key)
      setCopied(true)
    } catch {
      setCopied(false)
    }
  }

  return (
    <div className="page admin-page">
      <header className="topbar">
        <h1>Access keys</h1>
        <Link to="/" className="topbar-link">Back to chat</Link>
      </header>

      {error && <p className="error">{error}</p>}

      <section className="admin-card">
        <h2>Issue a key</h2>
        <form className="admin-form" onSubmit={onCreate}>
          <label>
            Name
            <input value={name} onChange={(e) => setName(e.target.value)} maxLength={80}
                   placeholder="e.g. Prof. A" required />
          </label>
          <label>
            Request limit
            <input value={limit} onChange={(e) => setLimit(e.target.value)} inputMode="numeric"
                   placeholder="empty = unlimited" />
          </label>
          <label className="admin-note">
            Note
            <input value={note} onChange={(e) => setNote(e.target.value)} maxLength={300}
                   placeholder="optional" />
          </label>
          <button type="submit">Create key</button>
        </form>

        {issued && (
          <div className="admin-issued" role="status">
            <p>
              {issued.renewed ? 'New key' : 'Key'} for <strong>{issued.name}</strong>.
              {issued.renewed ? ' The previous key no longer works.' : ''} You can show it
              again from the list below.
            </p>
            <code>{issued.key}</code>
            <div className="admin-issued-actions">
              <button type="button" onClick={() => void copyIssued()}>
                {copied ? 'Copied' : 'Copy'}
              </button>
              <button type="button" onClick={() => setIssued(null)}>Done</button>
            </div>
          </div>
        )}
      </section>

      <section className="admin-card">
        <h2>Keys</h2>
        {keys === null ? (
          <p>Loading…</p>
        ) : keys.length === 0 ? (
          <p className="admin-empty">No keys issued yet.</p>
        ) : (
          <div className="admin-table-wrap">
            <table className="admin-table">
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Status</th>
                  <th>Used</th>
                  <th>Limit</th>
                  <th>Tokens (in / out)</th>
                  <th>Last request</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {keys.map((k) => (
                  <tr key={k.id} className={k.revoked ? 'revoked' : undefined}>
                    <td>
                      <span className="admin-name">{k.name}</span>
                      {k.note && <span className="admin-subtle">{k.note}</span>}
                    </td>
                    <td>{k.revoked ? 'revoked' : k.remaining === 0 ? 'limit reached' : 'active'}</td>
                    <td>{k.used}</td>
                    <td>
                      <span>{k.limit === null ? 'unlimited' : k.limit}</span>
                      <span className="admin-limit-edit">
                        <input
                          aria-label={`New limit for ${k.name}`}
                          inputMode="numeric"
                          placeholder="new"
                          value={limitDrafts[k.id] ?? ''}
                          onChange={(e) => setLimitDrafts((d) => ({ ...d, [k.id]: e.target.value }))}
                        />
                        <button
                          type="button"
                          disabled={!(Number.parseInt(limitDrafts[k.id] ?? '', 10) >= 1)}
                          onClick={() => void run(async () => {
                            await updateKey(k.id, { limit: Number.parseInt(limitDrafts[k.id], 10) })
                            setLimitDrafts((d) => ({ ...d, [k.id]: '' }))
                          })}
                        >
                          Set
                        </button>
                        {k.limit !== null && (
                          <button type="button"
                                  onClick={() => void run(() => updateKey(k.id, { unlimited: true }))}>
                            Unlimited
                          </button>
                        )}
                      </span>
                    </td>
                    <td>
                      {k.log.prompt_tokens.toLocaleString()} / {k.log.completion_tokens.toLocaleString()}
                    </td>
                    <td>{formatDate(k.log.last_request_at ?? k.last_used_at)}</td>
                    <td className="admin-actions">
                      {k.retrievable ? (
                        <button type="button"
                                onClick={() => void run(async () => {
                                  const shown = await showKey(k.id)
                                  setIssued({ name: k.name, key: shown.key })
                                  setCopied(false)
                                })}>
                          Show key
                        </button>
                      ) : confirmRenew === k.id ? (
                        <>
                          <button type="button"
                                  title="The current key stops working"
                                  onClick={() => void run(async () => {
                                    const renewed = await regenerateKey(k.id)
                                    setIssued({ name: k.name, key: renewed.key, renewed: true })
                                    setCopied(false)
                                    setConfirmRenew(null)
                                  })}>
                            Confirm new key
                          </button>
                          <button type="button" onClick={() => setConfirmRenew(null)}>Cancel</button>
                        </>
                      ) : (
                        <button type="button"
                                title="This key cannot be shown again; issue a new one for the same person"
                                onClick={() => setConfirmRenew(k.id)}>
                          New key
                        </button>
                      )}
                      <button type="button"
                              onClick={() => void run(() => updateKey(k.id, { revoked: !k.revoked }))}>
                        {k.revoked ? 'Restore' : 'Revoke'}
                      </button>
                      {k.used > 0 && (
                        <button type="button"
                                onClick={() => void run(() => updateKey(k.id, { reset_usage: true }))}>
                          Reset count
                        </button>
                      )}
                      {confirmDelete === k.id ? (
                        <>
                          <button type="button" className="danger"
                                  onClick={() => void run(async () => {
                                    await deleteKey(k.id)
                                    setConfirmDelete(null)
                                  })}>
                            Confirm delete
                          </button>
                          <button type="button" onClick={() => setConfirmDelete(null)}>Cancel</button>
                        </>
                      ) : (
                        <button type="button" className="danger" onClick={() => setConfirmDelete(k.id)}>
                          Delete
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className="admin-subtle">
          Every chat message counts against a key's limit. A revoked or deleted key logs its holder
          out on their next request; the author key is set in the environment and is not listed.
        </p>
      </section>
    </div>
  )
}
