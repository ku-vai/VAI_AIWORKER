import { css } from '@emotion/react'
import { useEffect, useRef, useState } from 'react'
import type { mountSnapshot } from '../viewport/snapshot'

const frame = css({
  position: 'relative',
  overflow: 'hidden',
  background: '#303649',
  height: 'clamp(200px,30vh,330px)',
  borderRadius: 12,
  color: 'white',
  display: 'grid',
  placeItems: 'center',
  '& canvas': {
    width: '100%',
    height: '100%',
    position: 'absolute',
    inset: 0,
    cursor: 'grab',
    touchAction: 'none',
  },
  '& small': {
    color: 'white',
    position: 'absolute',
    top: 10,
    left: 12,
    padding: '4px 8px',
    background: '#11182cb5',
    borderRadius: 6,
    pointerEvents: 'none',
  },
  '& span': { position: 'relative' },
})

type View = Awaited<ReturnType<typeof mountSnapshot>>

export function PoseView({ names, q, label }: { names: string[]; q: number[]; label: string }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [view, setView] = useState<View>()
  const [error, setError] = useState(false)
  useEffect(() => {
    const target = canvas.current
    if (!target) return
    let closed = false
    let pane: View | undefined
    const fail = () => {
      if (!closed) setError(true)
    }
    target.addEventListener('webglcontextlost', fail)
    import('../viewport/snapshot')
      .then(async ({ mountSnapshot }) => {
        if (closed) return
        const mounted = await mountSnapshot(target, names)
        if (closed) mounted.dispose()
        else {
          pane = mounted
          setView(mounted)
        }
      })
      .catch(fail)
    return () => {
      closed = true
      target.removeEventListener('webglcontextlost', fail)
      pane?.dispose()
    }
  }, [names])
  useEffect(() => view?.move(q), [view, q])
  return (
    <div css={frame}>
      <canvas ref={canvas} aria-label={`SG2 ${label} 모형. 드래그로 회전, 휠로 확대`} />
      <small>{label}</small>
      {error ? (
        <span>3D 미리보기를 열 수 없습니다.</span>
      ) : !view ? (
        <span>모형 불러오는 중…</span>
      ) : null}
    </div>
  )
}
