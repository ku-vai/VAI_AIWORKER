import type { Preset } from '../types'

export const ampConditions = (presets: Preset[]) =>
  presets
    .filter((p) => p.policy === 'amp1' && p.condition)
    .sort((a, b) => (a.condition?.length ?? 0) - (b.condition?.length ?? 0))

export const usesDepthCameras = (preset?: Preset) => preset?.policy === 'amp1' && !!preset.depth

export function selectedWrists(preset: Preset, override?: string[]) {
  return override ?? (usesDepthCameras(preset) ? [] : (preset.wrist_cameras ?? []))
}
