import type { Live, Trial } from '../types'

type Props = { live: Live; trial?: never } | { trial: Trial; live?: never }

/** A Python tool reply can return observations without advancing the simulator. */
export function AmpProgress({ trial, live }: Props) {
  if (trial && trial.controller !== 'amp1_sdk') return null
  const calls = trial?.turns.length ?? live?.turn ?? 0
  const replies = trial
    ? trial.turns
        .filter((t) => t.plan || t.tool)
        .map((t) => ({ tool: t.tool, count: t.actual?.length ?? 0 }))
    : (live.replies ?? [])
  const steps = live?.executed ?? replies.reduce((sum, t) => sum + t.count, 0)
  let idle = 0
  for (const [i, reply] of replies.entries()) {
    if (reply.tool?.includes('finish_episode') || reply.tool?.includes('submit_report')) {
      idle = 0
      break
    }
    // The next model request confirms that AMP returned the preceding tool result.
    if (reply.count || !reply.tool) idle = 0
    else if (i + 1 < calls) idle++
  }
  return (
    <small css={{ marginTop: 6, fontVariantNumeric: 'tabular-nums' }}>
      모델 응답 {replies.length}회 · 로봇 제어 {steps}스텝
      {idle >= 3 && live?.phase !== 'evaluating' && (
        <span css={{ display: 'block', color: '#834d13' }}>
          최근 {idle}회 연속 도구를 실행했지만 제어 스텝은 늘지 않았습니다.
        </span>
      )}
    </small>
  )
}
