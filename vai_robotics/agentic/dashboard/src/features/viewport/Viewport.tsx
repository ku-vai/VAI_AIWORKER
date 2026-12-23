import { RotateCcw } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import type { mount } from './scene'
import { viewport } from './viewport.styles'

export function Viewport({ unavailable }: { unavailable: () => void }) {
  const ref = useRef<HTMLCanvasElement>(null)
  const control = useRef<ReturnType<typeof mount> | undefined>(undefined)
  const [message, setMessage] = useState('SG2 모델 불러오는 중…')
  useEffect(() => {
    const canvas = ref.current
    if (!canvas) return
    let closed = false
    import('./scene')
      .then(({ mount }) => {
        if (!closed) control.current = mount(canvas, setMessage, unavailable)
      })
      .catch(() => {
        if (!closed) unavailable()
      })
    return () => {
      closed = true
      control.current?.dispose()
      control.current = undefined
    }
  }, [unavailable])
  return (
    <div css={viewport}>
      <canvas ref={ref} aria-label="FFW-SG2 3D 자세. 드래그로 회전하고 휠로 확대합니다." />
      {message ? (
        <span role="status">{message}</span>
      ) : (
        <>
          <div className="video-label">
            <i className="dot" />
            3D LIVE
          </div>
          <button
            className="icon home-view"
            type="button"
            aria-label="기본 시점으로"
            title="기본 시점으로"
            onClick={() => control.current?.center()}
          >
            <RotateCcw />
          </button>
        </>
      )}
    </div>
  )
}
