import type { Turn } from '../../types'

function object(value: unknown): Record<string, unknown> | undefined {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : undefined
}

export function InputSummary({ turn }: { turn: Turn }) {
  const context = turn.context ?? {}
  const states = Array.isArray(context.proprioception) ? context.proprioception : []
  const latest = object(states.at(-1)) ?? context
  const joints = object(latest.joints)
  const channels = [
    `이미지 ${turn.images?.length ?? 0}장`,
    typeof context.replayed_images === 'number' &&
      context.replayed_images > 0 &&
      `이전 이미지 ${context.replayed_images}장 재전송`,
    typeof context.omitted_images === 'number' &&
      context.omitted_images > 0 &&
      `이전 이미지 ${context.omitted_images}장 경로로 대체`,
    Array.isArray(context.tools) &&
      context.tools.length > 0 &&
      `사용 가능 도구 ${context.tools.join(' · ')}`,
    Array.isArray(context.roles) && `메시지 ${context.roles.length}개`,
    joints && `관절 ${Object.keys(joints).filter((id) => id !== 'gripper_closed').length}개`,
    (latest.gripper_closed != null || joints?.gripper_closed != null) && '그리퍼 닫힘',
    latest.ee_pos && '말단 위치와 자세',
    context.calibration && '카메라 보정',
    latest.fingertips && '집게 좌표',
    latest.eef && '집게 자세',
    latest.cameras && '카메라 자세',
    context.tracking && '추적 오차',
    context.last_rejection && '직전 거부 사유',
    context.observation && '손목과 그리퍼',
    context.wrist_bounds_mm && 'Safety Box',
    Array.isArray(context.depth_points) &&
      context.depth_points.length > 0 &&
      `깊이 표본 ${context.depth_points.length}개`,
    context.cloth && '천 상태',
    states.length > 1 && `로봇 상태 ${states.length}시점`,
  ]
  const histories = {
    history: '이전 지시',
    executed: '누적 동작',
    prior_replies: '이전 응답',
    tool_history: '도구 이력',
  }
  for (const [key, label] of Object.entries(histories)) {
    const items = context[key]
    if (Array.isArray(items)) channels.push(`${label} ${items.length}건`)
  }
  return (
    <section className="inputs" aria-label="모델이 받은 정보">
      {typeof context.instruction === 'string' && (
        <p>
          <b>지시</b> {context.instruction}
        </p>
      )}
      <div className="chips">
        {channels.map((item) => typeof item === 'string' && <span key={item}>{item}</span>)}
      </div>
    </section>
  )
}
