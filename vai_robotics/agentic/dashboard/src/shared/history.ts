import type { HistoryMode, Preset } from '../types'

export const historyNames: Record<HistoryMode, string> = {
  independent: '독립 호출',
  sampled_observations: '지정 시점 관측',
  codex_thread: 'Codex 대화 유지',
  explicit_replay: '이력 첨부',
  tool_transcript: '도구 기록 첨부',
}

export const historyDescriptions: Record<HistoryMode, string> = {
  independent: '매번 새로 호출합니다. 이전 대화는 이어지지 않습니다.',
  sampled_observations: '지정된 시점의 이미지와 상태만 첨부합니다. 이전 대화는 이어지지 않습니다.',
  codex_thread:
    '실행마다 새 대화를 엽니다. 다음 턴부터 같은 대화에 새 관측을 추가합니다. 대화는 로컬에 저장될 수 있습니다.',
  explicit_replay: '정책에 지정된 응답과 이미지만 골라 매 호출에 첨부합니다.',
  tool_transcript: '이전 도구 요청과 결과를 텍스트로 첨부하고, 요청한 카메라 이미지만 전달합니다.',
}

export const historyFor = (preset: Preset, model: string) =>
  model.startsWith('api/') ? preset.api_history_mode : preset.history_mode

export function historySummary(preset: Preset, models: string[]) {
  const modes = new Set(models.map((model) => historyFor(preset, model)))
  if (modes.size > 1)
    return `${historyNames[preset.history_mode]} · API ${historyNames[preset.api_history_mode]}`
  return historyNames[historyFor(preset, models[0] ?? '')]
}
