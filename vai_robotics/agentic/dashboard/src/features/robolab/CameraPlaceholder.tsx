import { Camera, LoaderCircle } from 'lucide-react'
import { taskDetails, taskName, useLab } from '../../shared'
import { placeholder } from './robolab.styles'

export function CameraPlaceholder() {
  const { s, records } = useLab()
  const failed = !s.busy && s.live.phase === 'failed'
  const first = !records.some((r) => r.scene === 'robolab' && r.session === s.session)
  return (
    <div css={placeholder} role="status">
      {s.busy ? <LoaderCircle /> : <Camera />}
      <b>{taskName(s.live.task ?? s.task)}</b>
      <small>DROID · {taskDetails(s)}</small>
      <p>
        {failed
          ? '카메라 영상을 받지 못했습니다. 실행 기록에서 오류를 확인하세요.'
          : s.busy
            ? first
              ? 'Isaac Sim 준비 중… 첫 실행에는 시간이 걸릴 수 있습니다.'
              : '새 에피소드 준비 중…'
            : '실험을 실행하면 왼쪽, 오른쪽, 손목 카메라 영상이 표시됩니다.'}
      </p>
    </div>
  )
}
