/**
 * Past conversations, in the chat's left panel: open one to carry on, rename
 * or delete it. Grouped by when it was last used.
 *
 * Deleting hides a conversation from its owner. On the server it is kept,
 * marked deleted, with the traces and request log of what it generated, which
 * name it by id (see `backend/simchat/conversations.py`).
 */

import { useEffect, useRef, useState } from 'react'

import type { ConversationSummary } from '@/api/conversations'

function group(updatedAt: string, now: Date): string {
  const day = (d: Date) => new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime()
  const days = Math.round((day(now) - day(new Date(updatedAt))) / 86_400_000)
  if (days <= 0) return 'Today'
  if (days === 1) return 'Yesterday'
  if (days < 7) return 'Previous 7 days'
  return 'Earlier'
}

export function ConversationList({
  conversations,
  activeId,
  disabled,
  onOpen,
  onRename,
  onDelete,
}: {
  conversations: ConversationSummary[]
  activeId: string | null
  /** While an answer is on its way: switching would lose where it lands. */
  disabled: boolean
  onOpen: (id: string) => void
  onRename: (id: string, title: string) => void
  onDelete: (id: string) => void
}) {
  const [editing, setEditing] = useState<string | null>(null)
  const [draft, setDraft] = useState('')
  const [confirming, setConfirming] = useState<string | null>(null)
  const input = useRef<HTMLInputElement>(null)

  useEffect(() => {
    if (editing) input.current?.select()
  }, [editing])

  if (conversations.length === 0) return null

  const now = new Date()
  const groups: { label: string; items: ConversationSummary[] }[] = []
  for (const c of conversations) {
    const label = group(c.updated_at, now)
    const last = groups[groups.length - 1]
    if (last && last.label === label) last.items.push(c)
    else groups.push({ label, items: [c] })
  }

  function finishRename(id: string) {
    const title = draft.trim()
    setEditing(null)
    if (title && title !== conversations.find((c) => c.id === id)?.title) onRename(id, title)
  }

  return (
    <nav className="conversations" aria-label="Past conversations">
      {groups.map((g) => (
        <div key={g.label} className="conversations-group">
          <h3>{g.label}</h3>
          <ul>
            {g.items.map((c) => (
              <li key={c.id} className={c.id === activeId ? 'conversation active' : 'conversation'}>
                {editing === c.id ? (
                  <input
                    ref={input}
                    className="conversation-rename"
                    value={draft}
                    maxLength={80}
                    aria-label="Conversation title"
                    onChange={(e) => setDraft(e.target.value)}
                    onBlur={() => finishRename(c.id)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') finishRename(c.id)
                      if (e.key === 'Escape') setEditing(null)
                    }}
                  />
                ) : confirming === c.id ? (
                  <span className="conversation-confirm" role="alertdialog" aria-label="Delete this conversation?">
                    <span>Delete?</span>
                    <button
                      type="button"
                      className="confirm-yes"
                      onClick={() => {
                        setConfirming(null)
                        onDelete(c.id)
                      }}
                      autoFocus
                    >
                      Delete
                    </button>
                    <button type="button" className="confirm-no" onClick={() => setConfirming(null)}>
                      Keep
                    </button>
                  </span>
                ) : (
                  <>
                    <button
                      type="button"
                      className="conversation-open"
                      title={c.title}
                      disabled={disabled}
                      onClick={() => onOpen(c.id)}
                    >
                      {c.pending && <span className="conversation-pending" title="Answering…" aria-label="Answering" />}
                      {c.title}
                    </button>
                    <span className="conversation-actions">
                      <button
                        type="button"
                        title="Rename"
                        aria-label={`Rename ${c.title}`}
                        disabled={disabled}
                        onClick={() => {
                          setDraft(c.title)
                          setEditing(c.id)
                        }}
                      >
                        ✎
                      </button>
                      <button
                        type="button"
                        title="Delete"
                        aria-label={`Delete ${c.title}`}
                        disabled={disabled}
                        onClick={() => setConfirming(c.id)}
                      >
                        ×
                      </button>
                    </span>
                  </>
                )}
              </li>
            ))}
          </ul>
        </div>
      ))}
    </nav>
  )
}
