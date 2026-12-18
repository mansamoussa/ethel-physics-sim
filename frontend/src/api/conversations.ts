/** Saved chat conversations (`backend/simchat/routes/conversations.py`). */

import { request } from '@/api/client'

export interface ConversationSummary {
  id: string
  title: string
  created_at: string
  updated_at: string
  count: number
  /** A reply is still being written into it. */
  pending?: boolean
}

export interface SavedConversation<M> {
  id: string
  title: string
  created_at: string
  updated_at: string
  messages: M[]
}

export async function listConversations(): Promise<ConversationSummary[]> {
  return (await request<{ conversations: ConversationSummary[] }>('/conversations')).conversations
}

export function getConversation<M>(id: string): Promise<SavedConversation<M>> {
  return request<SavedConversation<M>>(`/conversations/${encodeURIComponent(id)}`)
}

export function saveConversation<M>(id: string, messages: M[]): Promise<Omit<ConversationSummary, 'count'>> {
  return request(`/conversations/${encodeURIComponent(id)}`, {
    method: 'PUT',
    body: JSON.stringify({ messages }),
  })
}

export function renameConversation(id: string, title: string): Promise<Omit<ConversationSummary, 'count'>> {
  return request(`/conversations/${encodeURIComponent(id)}`, {
    method: 'PATCH',
    body: JSON.stringify({ title }),
  })
}

export function deleteConversation(id: string): Promise<{ deleted: boolean }> {
  return request(`/conversations/${encodeURIComponent(id)}`, { method: 'DELETE' })
}

/** A fresh id for a conversation, made on its first message. */
export function newConversationId(): string {
  const random =
    typeof crypto !== 'undefined' && 'randomUUID' in crypto
      ? crypto.randomUUID()
      : `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 10)}`
  return `c-${random}`
}
