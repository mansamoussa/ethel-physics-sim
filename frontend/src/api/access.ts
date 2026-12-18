/**
 * Where the access key lives on the client.
 *
 * `localStorage` rather than a cookie: the key is a bearer credential sent as a
 * header, so it needs no cookie semantics, and keeping it out of cookies means
 * no CSRF surface — a cross-site form post cannot attach a header.
 *
 * The subscription exists so that a 401 anywhere in the app can drop the key
 * and have the gate reappear, without every caller having to know about the
 * gate. A key that has been rotated on the server should not leave the user
 * staring at a chat box that fails on every message.
 */

const STORAGE_KEY = 'simchat.accessKey'

const listeners = new Set<() => void>()

function notify(): void {
  for (const listener of listeners) listener()
}

/** Safari in private mode throws on `localStorage` access rather than
 *  returning null, and an unhandled throw here would blank the whole page. */
function safely<T>(read: () => T, fallback: T): T {
  try {
    return read()
  } catch {
    return fallback
  }
}

export function getAccessKey(): string | null {
  return safely(() => localStorage.getItem(STORAGE_KEY), null)
}

export function setAccessKey(key: string): void {
  safely(() => localStorage.setItem(STORAGE_KEY, key), undefined)
  notify()
}

export function clearAccessKey(): void {
  safely(() => localStorage.removeItem(STORAGE_KEY), undefined)
  notify()
}

/** Subscribe to key changes. Returns an unsubscribe function. */
export function onAccessKeyChange(listener: () => void): () => void {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}
