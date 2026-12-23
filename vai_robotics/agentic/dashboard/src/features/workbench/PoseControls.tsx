import { css } from '@emotion/react'
import { RotateCcw, UnfoldHorizontal } from 'lucide-react'
import { useState } from 'react'
import { useLab } from '../../shared'
import type { Live } from '../../types'
import { PoseDialog } from '../sg2/PoseDialog'

const bar = css({
  borderTop: '1px solid var(--line)',
  padding: '12px 20px',
  flexWrap: 'wrap',
  gap: 10,
  fontSize: 13,
  '& .pose-actions': { display: 'flex', flexWrap: 'wrap', gap: 8, marginLeft: 'auto' },
  '& .pose-actions button': { flexShrink: 0 },
  '@media (max-width: 1120px)': { padding: '12px 15px' },
  '@media (max-width: 480px)': {
    '& .pose-actions': { width: '100%' },
    '& .pose-actions button': { flexGrow: 1, fontSize: 12, paddingInline: 9 },
  },
})

type Pose = NonNullable<Live['operation']>
const names: Record<Pose, string> = {
  bringup: 'Bringup 자세로 복귀',
  reset: 'Reset · 접기',
}

function status(live: Live) {
  if (!live.operation) return '두 동작 모두 양쪽 그리퍼가 열립니다.'
  const legacy = live.operation === 'reset' && live.pose_target !== 'worker_shutdown'
  const name = legacy ? '이전 Reset' : names[live.operation]
  switch (live.phase) {
    case 'completed':
      if (legacy) {
        return '이전 Reset 완료 · Bringup 자세로 복귀했습니다.'
      }
      return live.operation === 'reset'
        ? 'Reset 완료 · worker_shutdown 자세로 양팔을 접었습니다.'
        : 'Bringup 자세로 복귀했습니다.'
    case 'no_action':
      if (legacy) return '이전 Reset · 이미 Bringup 자세여서 동작하지 않았습니다.'
      return live.operation === 'reset'
        ? '이미 worker_shutdown 접기 자세입니다.'
        : '이미 Bringup 자세입니다. 동작하지 않았습니다.'
    case 'stopped':
      return live.stop_reason === 'operator_link_lost'
        ? '실행 화면과 연결이 끊겨 동작을 중지했습니다.'
        : `${name} 중지`
    default:
      return `${name} 실패 · 오류 내용을 확인하세요.`
  }
}

export function PoseControls() {
  const { s, posting, offline } = useLab()
  const [selection, setSelection] = useState<Pose | null>(null)
  const blocked = posting || offline || s.busy || !s.real_enabled || !s.wrist_bounds_mm
  const close = () => setSelection(null)
  return (
    <div css={bar} className="row">
      <span className="muted" role="status">
        {status(s.live)}
      </span>
      <div className="pose-actions">
        <button type="button" id="bringup" disabled={blocked} onClick={() => setSelection('bringup')}>
          <RotateCcw /> {names.bringup}
        </button>
        <button type="button" id="reset-pose" disabled={blocked} onClick={() => setSelection('reset')}>
          <UnfoldHorizontal /> {names.reset}
        </button>
      </div>
      {selection && <PoseDialog key={s.session} operation={selection} close={close} blocked={blocked} />}
    </div>
  )
}
