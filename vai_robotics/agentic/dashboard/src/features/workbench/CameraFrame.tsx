import { useEffect, useRef, useState } from 'react'
import { cameraLabel, useLab } from '../../shared'
import { CameraPlaceholder } from '../robolab'

export function CameraFrame({ wrist }: { wrist?: string }) {
  const {
    s: { has_frame, busy, mode, live, scene },
  } = useLab()
  const [frame, setFrame] = useState('')
  const [failed, setFailed] = useState(false)
  const img = useRef<HTMLImageElement>(null)
  useEffect(() => {
    if (!has_frame) return
    const view = wrist ? `&camera=${encodeURIComponent(wrist)}&trial=${live.id}` : ''
    const refresh = () => setFrame(`/api/frame?t=${Date.now()}${view}`)
    refresh()
    if (!busy || (mode !== 'real' && live.phase !== 'moving')) return
    const timer = setInterval(() => {
      if (!document.hidden && img.current?.complete) refresh()
    }, 100)
    return () => clearInterval(timer)
  }, [has_frame, busy, live.phase, live.id, mode, wrist])
  if (scene === 'robolab' && (!has_frame || !frame)) return <CameraPlaceholder />
  if (!has_frame || !frame) return <span>첫 관측을 기다리는 중입니다.</span>
  return (
    <>
      <img
        ref={img}
        src={frame}
        onError={() => setFailed(true)}
        onLoad={() => setFailed(false)}
        alt={
          wrist
            ? `${cameraLabel(wrist)} 카메라`
            : scene === 'robolab'
              ? 'DROID 좌측, 우측, 손목 카메라'
              : scene === 'tabletop'
                ? 'UR5e 작업대 카메라'
                : 'FFW-SG2 로봇 카메라'
        }
      />
      <div className="video-label">
        {failed
          ? '영상 수신 대기 중'
          : wrist
            ? cameraLabel(wrist)
            : mode === 'real' && !busy
              ? 'LAST FRAME'
              : 'CAMERA'}
      </div>
    </>
  )
}
