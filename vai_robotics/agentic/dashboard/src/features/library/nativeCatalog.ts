export const actions = {
  eef: '절대 EEF',
  jointpos: '절대 관절',
  joint: '절대 관절',
  delta_eef: '변위 EEF',
  relative_eef: '상대 EEF',
  relative_jointpos: '상대 관절',
  delta_jointpos: '관절 증분',
  bspline_jointpos: '관절 B-spline',
  cosmos: 'Cosmos3 제안 검토',
}
export const geometry = {
  gripper_camera_geometry_prompt: '그리퍼와 카메라',
  baseline: '제외',
  gripper_geometry_prompt: '그리퍼만',
  camera_geometry_prompt: '카메라만',
}
export const planning = { explicit: '계획 요청', off: '계획 지시 생략', discourage: '계획 억제' }
export const textHistory = {
  full: '이전 응답 전체',
  none: '이전 응답 제외',
  sampled: '해당 시점의 이전 응답',
}

type NativePreset = {
  id: string
  label: string
  model: string
  effort: string
  instruction: string
}
export type NvidiaPreset = NativePreset & {
  policy: 'direct' | 'agentic' | 'orchestrated'
  action: keyof typeof actions
  geometry: keyof typeof geometry
  planning: keyof typeof planning
  visual: 'current' | 'full' | 'sampled'
  text: keyof typeof textHistory | 'bounded'
  offsets: number[]
  horizon: [number, number]
  feedback: boolean
  tools: boolean
  persistent: boolean
  control_hz: number
  image_size: [number, number]
}
type ApplePreset = NativePreset & {
  description: string
  benchmark: 'robolab' | 'capgym' | 'robodojo'
  harness: string
  corpus: string | null
  variants: number
  episodes: number | null
}
export type NativeCatalog = {
  report: string
  repository: string
  tasks: string[]
} & ({ presets: ApplePreset[]; runs: number } | { presets: NvidiaPreset[]; seeds: number[] })

export type Field = [label: string, value: string]
