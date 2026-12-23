import { Maximize2, Minimize2, ShieldCheck } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { cameraLabel, Modal, media, Tabs, taskName, title, useLab, videoAvailable } from '../../shared'
import { Viewport } from '../viewport'
import { CameraFrame } from './CameraFrame'
import { camera } from './camera.styles'
import { PoseControls } from './PoseControls'
import { Safety } from './Safety'

export function CameraView() {
  const { s, records, presets } = useLab()
  const benchmark = s.scene === 'robolab' || s.scene === 'tabletop'
  const [view, setView] = useState(benchmark ? 'camera' : '3d')
  const [fallback, setFallback] = useState(false)
  const [expanded, setExpanded] = useState(false)
  const [safety, setSafety] = useState(false)
  const screen = useRef<HTMLDivElement>(null)
  const { live, busy } = s
  const latest = live.operation
    ? records.find((r) => r.session === s.session)
    : records.find((r) => r.id === live.id)
  const recorded = !busy && latest && videoAvailable(latest) ? latest : undefined
  const supervising = busy && s.mode === 'real'
  const unavailable = useCallback(() => {
    setFallback(true)
    setView('camera')
  }, [])
  useEffect(() => {
    function handle() {
      setExpanded(document.fullscreenElement === screen.current)
    }
    document.addEventListener('fullscreenchange', handle)
    return () => document.removeEventListener('fullscreenchange', handle)
  }, [])
  useEffect(() => {
    if (supervising) {
      setSafety(false)
      if (document.fullscreenElement === screen.current) document.exitFullscreen()
    }
  }, [supervising])
  useEffect(() => {
    if (!recorded && view === 'replay') setView(benchmark || fallback ? 'camera' : '3d')
  }, [view, recorded, fallback, benchmark])
  const wrists = supervising ? (live.camera_views?.slice(1) ?? []) : []
  const wrist = wrists.includes(view) ? view : undefined
  useEffect(() => {
    if (view.startsWith('wrist_') && !wrist) setView('camera')
  }, [view, wrist])
  const items = [['camera', wrists.length ? cameraLabel(s.camera) : '카메라']]
  for (const name of wrists) items.push([name, cameraLabel(name)])
  if (!benchmark) items.unshift(['3d', '3D'])
  if (recorded) items.push(['replay', '최근 영상'])
  return (
    <section css={camera} className="panel camera">
      <div className="screen" ref={screen}>
        {view === 'replay' && recorded ? (
          <video
            controls
            autoPlay
            muted
            playsInline
            src={media(recorded, recorded.motion_s ? 'motion.mp4' : 'full.mp4')}
          />
        ) : benchmark || view === 'camera' || wrist ? (
          <CameraFrame key={`${live.id ?? s.session}/${view}`} wrist={wrist} />
        ) : (
          <Viewport unavailable={unavailable} />
        )}
        {!supervising && document.fullscreenEnabled && (
          <button
            type="button"
            className="fullscreen icon"
            aria-label={expanded ? '확대 종료' : '화면 확대'}
            onClick={() => {
              if (expanded) document.exitFullscreen()
              else screen.current?.requestFullscreen()
            }}
          >
            {expanded ? <Minimize2 /> : <Maximize2 />}
          </button>
        )}
      </div>
      <div className="row camera-foot">
        <div className="inline">
          {items.length > 1 ? (
            <Tabs
              items={items}
              value={view}
              label="관측 화면"
              onChange={(v) => {
                setView(v)
                setFallback(false)
              }}
            />
          ) : (
            <b>{s.scene === 'tabletop' ? 'UR5e' : 'DROID'}</b>
          )}
          {!wrists.length && (
            <span className="muted optional">
              {s.scene === 'tabletop'
                ? 'PyBullet'
                : benchmark
                  ? 'Isaac Sim'
                  : s.mode === 'real'
                    ? s.camera
                    : 'MuJoCo'}
            </span>
          )}
        </div>
        {benchmark ? (
          <span className="muted">
            {live.task && s.has_frame
              ? `${taskName(live.task)} · ${title(presets[live.preset ?? ''])}`
              : s.scene === 'tabletop'
                ? '작업대 RGB'
                : '좌측 · 우측 · 손목'}
          </span>
        ) : (
          <button
            type="button"
            className="link safe"
            disabled={supervising}
            onClick={() => setSafety(true)}
          >
            <ShieldCheck />
            Safety Box
          </button>
        )}
      </div>
      {s.mode === 'real' && s.scene === 'arm' && !busy && <PoseControls key={s.session} />}
      {fallback && <p className="warning">3D 화면을 초기화할 수 없어 카메라로 전환했습니다.</p>}
      {safety && (
        <Modal title="Safety Box" close={() => setSafety(false)}>
          <Safety />
        </Modal>
      )}
    </section>
  )
}
