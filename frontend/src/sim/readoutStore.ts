/**
 * A tiny external store for readout samples.
 *
 * Exists to keep 20 Hz sampling from re-rendering the scene. Routing samples
 * through React state in the renderer meant every sample re-rendered
 * `<SceneGraph>`, and each re-render handed `<RigidBody>` a freshly built
 * `linearVelocity` array — which Rapier re-applies, overwriting whatever
 * velocity the physics had just integrated.
 *
 * The result looked like gravity had been switched off: projectiles flew in
 * straight lines and a box that should have slid down a ramp never got past
 * 0.03 m/s, because its velocity was reset to zero 20 times a second. Only the
 * readout panel may re-render on a sample; the scene must not.
 */

import { useSyncExternalStore } from 'react'
import type { ReadoutSample } from '@/sim/Readouts'
import type { CheckResult } from '@/sim/liveChecks'

/** What the panel shows: the readouts, and each declared law's live check. */
export interface ReadoutFrame {
  samples: ReadoutSample[]
  checks: (CheckResult | null)[]
  /** The physics clock at this sample, so plots follow simulated time. */
  t?: number
  /** Held values taken so far: which moment, and when (physics time). */
  marks?: { label: string; moment: string; t: number }[]
}

export interface ReadoutStore {
  emit: (frame: ReadoutFrame) => void
  subscribe: (listener: () => void) => () => void
  getSnapshot: () => ReadoutFrame
}

const EMPTY: ReadoutFrame = { samples: [], checks: [] }

export function createReadoutStore(): ReadoutStore {
  let snapshot: ReadoutFrame = EMPTY
  const listeners = new Set<() => void>()

  return {
    emit(samples) {
      snapshot = samples
      for (const listener of listeners) listener()
    },
    subscribe(listener) {
      listeners.add(listener)
      return () => {
        listeners.delete(listener)
      }
    },
    getSnapshot() {
      return snapshot
    },
  }
}

export function useReadoutFrame(store: ReadoutStore): ReadoutFrame {
  return useSyncExternalStore(store.subscribe, store.getSnapshot, () => EMPTY)
}
