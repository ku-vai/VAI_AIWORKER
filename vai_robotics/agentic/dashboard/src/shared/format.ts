import type { InstructionVariant, Preset, Trial } from '../types'

export function surfaceLimits(table: NonNullable<Trial['sg2_table']>) {
  if (table.fingertip_limit_mm == null) return `팔·그리퍼 Z > ${table.limit_mm} mm`
  return `손끝 Z > ${table.fingertip_limit_mm} mm · 팔과 그리퍼 나머지 부분 Z > ${table.limit_mm} mm`
}

export const sec = (value?: number | null) =>
  typeof value === 'number' && Number.isFinite(value) ? `${value.toFixed(2)}초` : '—'
export const modelName = (name?: string) =>
  (name ?? '').replace(
    /^gpt-([\d.]+)-(.*)$/,
    (_, v: string, n: string) => `GPT-${v} ${n[0].toUpperCase()}${n.slice(1)}`,
  )
export const when = (date: string) =>
  new Date(date).toLocaleString('ko-KR', {
    month: 'numeric',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  })
export const toggle = (values: string[], id: string) =>
  values.includes(id) ? values.filter((v) => v !== id) : [...values, id]
export const environment = (r: Pick<Trial, 'mode' | 'scene'>) =>
  r.scene === 'tabletop'
    ? 'Tabletop · PyBullet'
    : r.scene === 'robolab'
      ? 'RoboLab · Isaac Sim'
      : r.mode === 'real'
        ? '실물 로봇'
        : r.scene === 'shirt'
          ? '티셔츠 조작'
          : '양팔 제어'
export const inputEnvironment = (r: Pick<Trial, 'mode' | 'scene'>) =>
  r.scene === 'arm' ? r.mode : r.scene
export const variantLabels: Record<InstructionVariant, string> = {
  default: '기본',
  vague: '모호한',
  specific: '상세',
}
export function taskName(id?: string | null) {
  return id?.replace(/Task$/, '').replace(/([a-z0-9])([A-Z])/g, '$1 $2') ?? 'RoboLab'
}
export function taskDetails(
  r: Partial<Pick<Trial, 'seed' | 'variant' | 'instruction' | 'task_instruction' | 'task_revision'>>,
) {
  const edited =
    r.task_instruction && r.instruction != null && r.instruction.trim() !== r.task_instruction.trim()
  const variant = edited ? '직접 입력' : r.variant && `${variantLabels[r.variant]} 지시`
  const revision = r.task_revision?.replace('google-tabletop-local-', '과제 ')
  return [r.seed != null ? `시드 ${r.seed}` : '', variant, 'id' in r && revision?.slice(0, 7)]
    .filter(Boolean)
    .join(' · ')
}
export const names: Record<string, string> = {
  manual: '직접 설정',
  direct: 'Direct',
  agentic: 'Agentic',
  amp1: 'AMP1 · RGB+C+D+T',
  'amp1-rgbd': 'AMP1 · RGB+C+D',
  'amp1-calibrated': 'AMP1 · RGB+C',
  'amp1-rgb': 'AMP1 · RGB',
  saycan: 'SayCan',
  'inner-monologue': 'Inner Monologue',
  'code-as-policies': 'Code as Policies',
}
const sg2Views: Record<string, string> = {
  head: '헤드',
  overhead: '작업대',
  wrist_left: '왼쪽 손목',
  wrist_right: '오른쪽 손목',
}
export const cameraLabel = (id: string) => sg2Views[id] ?? id
export const title = (p?: Preset, id = p?.id) => names[id || ''] || p?.label || id || '직접 설정'
export function setupName(
  r: Pick<
    Trial,
    | 'preset'
    | 'scene'
    | 'mode'
    | 'persistent'
    | 'configuration'
    | 'amp1_condition'
    | 'local_kernel'
    | 'camera_views'
  >,
  presets: Record<string, Preset>,
) {
  const presetLabel = r.amp1_condition
    ? `AMP1 · ${r.amp1_condition}`
    : title(presets[r.preset ?? ''], r.preset ?? undefined)
  const cameras =
    r.amp1_condition && r.camera_views?.length ? ` · ${r.camera_views.map(cameraLabel).join(' + ')}` : ''
  const kernel = r.local_kernel ? ` · 커널 ${r.local_kernel.sha256.slice(0, 8)}` : ''
  const label =
    (r.scene === 'robolab'
      ? `DROID · ${presetLabel}`
      : r.preset
        ? presetLabel
        : `${environment(r)} · 직접 설정`) +
    cameras +
    kernel
  const cfg = r.configuration
  if (cfg) {
    const previous = r.scene === 'tabletop' && cfg.revision === 2 ? ' · 고정 높이(v2)' : ''
    const keys = Object.keys(cfg.changes)
    const key = keys[0]
    const control = presets[r.preset ?? '']?.controls?.[key]
    const change =
      keys.length === 1 && control?.kind === 'select'
        ? control.choices[String(cfg.changes[key])]
        : undefined
    return `${label}${previous} · ${change ?? (keys.length ? `변경 ${cfg.id.slice(0, 5)}` : '기준')}`
  }
  return r.persistent ? `${label} · Codex 대화 유지` : label
}
export const phase: Record<string, string> = {
  starting: '준비 중',
  planning: '추론 중',
  perception: '집기 위치 예측 중',
  awaiting_focus: '실행 창 확인 대기',
  tools: '도구 실행 중',
  checking: '경로 검사',
  moving: '동작 중',
  encoding: '영상 저장 중',
  completed: '완료',
  evaluating: '결과 확인 중',
  no_action: '동작 없음',
  failed: '오류',
  stopped: '중지',
}
