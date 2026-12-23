import type { Control, Preset, Settings, Value, Variant } from '../../types'

export function display(control: Control | undefined, value: Value) {
  if (control?.kind === 'select') return control.choices[String(value)] ?? String(value)
  if (typeof value === 'boolean') return value ? '켬' : '끔'
  return String(value) || '없음'
}

export function summary(p: Preset | undefined, changes: Settings) {
  return (
    Object.entries(changes)
      .map(([key, v]) => {
        const f = p?.controls?.[key]
        return `${f?.label ?? key} ${display(f, v)}`
      })
      .join(' · ') || '기준 설정'
  )
}

export function activeControl(key: string, values: Settings) {
  if (['rgb_noise', 'depth_noise_mm', 'heatmap_noise'].includes(key)) return values.skill !== 'poses'
  if (key === 'helper_depth') return values.hierarchical !== false
  if (key === 'threshold_mm') return values.feedback !== 'objects'
  if (key === 'affordance_weight') return !values.fusion || values.fusion === 'product'
  if (key === 'done_prior') return values.fusion !== 'language'
  return true
}

export function changes(p: Preset, values: Settings) {
  return Object.fromEntries(
    Object.entries(p.controls ?? {}).flatMap(([key, f]) =>
      activeControl(key, values) && values[key] !== undefined && values[key] !== f.default
        ? [[key, values[key]]]
        : [],
    ),
  )
}

export function invalid(p: Preset, values: Settings) {
  return Object.entries(values).some(([key, v]) => {
    const f = p.controls?.[key]
    if (!f) return true
    if (f.kind === 'number')
      return (
        typeof v !== 'number' ||
        !Number.isFinite(v) ||
        v < f.min ||
        v > f.max ||
        Math.abs(v / f.step - Math.round(v / f.step)) > 1e-7
      )
    if (f.kind === 'boolean') return typeof v !== 'boolean'
    if (f.kind === 'select') return typeof v !== 'string' || !Object.hasOwn(f.choices, v)
    return typeof v !== 'string' || v.length > f.max
  })
}

export function equal(a: Variant, b: Variant) {
  return (
    a.preset === b.preset &&
    Object.keys(a.settings).length === Object.keys(b.settings).length &&
    Object.entries(a.settings).every(([key, v]) => b.settings[key] === v)
  )
}

export function ordered(setups: string[], variants: Variant[], order: Variant[]) {
  const selected: Variant[] = [...setups.map((preset) => ({ preset, settings: {} })), ...variants]
  if (!order.length) return selected
  const index = (v: Variant) => {
    const n = order.findIndex((item) => equal(item, v))
    return n < 0 ? order.length : n
  }
  return selected.sort((a, b) => index(a) - index(b))
}

export function unsupported(settings: Settings, models: string[]) {
  return (
    (settings.scoring === 'logprobs' || settings.generation === 'completion') &&
    models.some((m) => !m.startsWith('api/'))
  )
}

export function decisionLimit(p: Preset | undefined, values: Settings = {}) {
  const fields = p?.controls
  if (fields?.max_decisions)
    return `최대 ${values.max_decisions ?? fields.max_decisions.default}회 ${p?.id === 'saycan' ? '후보 선택' : '계획'}`
  if (fields?.max_calls) return `코드 생성 최대 ${values.max_calls ?? fields.max_calls.default}회`
  return ''
}

export function effective(p: Preset, values: Settings, model: string) {
  if (p.id === 'saycan') {
    const mode = values.scoring ?? 'auto'
    return mode === 'logprobs' || (mode === 'auto' && model === `api/${p.reference_model}`)
      ? '후보마다 토큰 로그 확률을 합산합니다. 서버의 echo와 logprobs 지원이 필요합니다.'
      : '선택한 모델이 후보별 점수를 매깁니다. 원본의 토큰 로그 확률과 다릅니다.'
  }
  if (p.id === 'code-as-policies')
    return values.generation === 'completion'
      ? 'Completion 방식으로 최대 512토큰, temperature 0과 모듈별 종료 문자열을 사용합니다.'
      : '모델에서 Python 코드를 구조화 응답으로 받습니다. 생성한 코드는 격리된 환경에서 실행합니다.'
  if (values.generation === 'completion')
    return 'Completion API로 논문의 목표와 동작 문장을 한 줄씩 이어 씁니다. 장면 피드백은 첫 동작 전에 하위 목표를 별도로 생성합니다.'
  return '언어 계획기는 물체 목록과 선택한 피드백을 받아 다음 동작을 정합니다.'
}
