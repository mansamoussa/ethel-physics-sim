/**
 * Slow motion: the world stepped at a fraction of real time.
 *
 * A reviewer asked to pause or slow a scene down, to see what happens at an
 * impact or at the top of a flight. Below 1×, `<Physics>` is paused and this
 * steps it instead, giving Rapier's own `step` a scaled frame time. The
 * world keeps its fixed timestep and its own accumulator, so the physics is
 * the same at every speed; only fewer steps happen per second of real time.
 * At 1× this does nothing and Rapier's own loop runs, as it always has.
 *
 * Rapier stops interpolating between steps while paused, so a 60 Hz scene
 * at ¼× moves in 15 Hz steps: fine for watching, and the readouts, held
 * values and live checks all follow the physics clock, not the frame clock.
 */

import { useFrame } from '@react-three/fiber'
import { useRapier } from '@react-three/rapier'

export function PhysicsClock({ speed, running }: { speed: number; running: boolean }) {
  const { step } = useRapier()
  useFrame((_, delta) => {
    if (running && speed !== 1) step(delta * speed)
  })
  return null
}
