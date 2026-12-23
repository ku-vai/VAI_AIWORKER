import {
  Braces,
  Check,
  ListOrdered,
  MessagesSquare,
  Move3d,
  Scan,
  Settings2,
  Workflow,
  X,
} from 'lucide-react'
import type { ReactNode } from 'react'
import { useEffect, useRef } from 'react'
import type { Preset, Trial } from '../types'
import { phase } from './format'
export function Logo() {
  return (
    <svg viewBox="0 0 36 36" width="33" height="33" fill="none" aria-hidden="true">
      <path d="M3 27 15 5Q18 0 21 5L34 29Q35 32 31 32H26L18 16 10 32H5Q0 32 3 27" fill="currentColor" />
      <path d="m13 31 5-10 5 10Z" fill="currentColor" />
    </svg>
  )
}
export function Icon({ preset, small = false }: { preset?: Preset; small?: boolean }) {
  const PolicyIcon = preset
    ? {
        direct: Move3d,
        agentic: Workflow,
        amp1: Scan,
        saycan: ListOrdered,
        'inner-monologue': MessagesSquare,
        'code-as-policies': Braces,
      }[preset.policy]
    : Settings2
  return (
    <span className={`picon ${preset?.policy || 'manual'}${small ? ' tiny' : ''}`}>
      <PolicyIcon />
    </span>
  )
}
export function Tick({ checked }: { checked: boolean }) {
  return (
    <span className={`tick ${checked ? 'on' : ''}`}>
      {checked && <Check size={12} strokeWidth={3} />}
    </span>
  )
}
export function Modal({
  title,
  close,
  children,
  size = '',
  footer,
}: {
  title: string
  close: () => void
  children: ReactNode
  size?: string
  footer?: ReactNode
}) {
  const ref = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    const d = ref.current
    d?.showModal()
    return () => d?.close()
  }, [])
  return (
    <dialog
      ref={ref}
      className={size}
      aria-label={title}
      onCancel={(e) => {
        e.preventDefault()
        close()
      }}
      onMouseDown={(e) => {
        if (e.target === ref.current) close()
      }}
    >
      <div className="modal">
        <header className="row">
          <h2>{title}</h2>
          <button type="button" className="icon plain" onClick={close} aria-label="닫기">
            <X />
          </button>
        </header>
        <div className="modal-content">{children}</div>
        {footer && <footer className="row">{footer}</footer>}
      </div>
    </dialog>
  )
}
export function Tabs({
  items,
  value,
  onChange,
  label,
}: {
  items: string[][]
  value: string
  onChange: (id: string) => void
  label: string
}) {
  return (
    <fieldset aria-label={label} className="tabs">
      {items.map(([id, text]) => (
        <button type="button" key={id} aria-pressed={value === id} onClick={() => onChange(id)}>
          {text}
        </button>
      ))}
    </fieldset>
  )
}
export function videoAvailable(r: Trial, kind: 'motion' | 'full' = 'full') {
  // Earlier recordings have duration fields only.
  return (
    (r.video_status == null || r.video_status === 'ready') &&
    r.full_s > 0 &&
    (kind === 'full' || r.motion_s > 0)
  )
}
export function videoNotice(r: Trial) {
  if (r.video_status === 'encoding') return '영상 저장 중'
  if (r.video_status === 'failed' && r.video_error) return '영상 저장 실패'
  return ''
}
export function BenchmarkStatus({ r }: { r: Trial }) {
  if (!r.task) return null
  const suite = r.scene === 'tabletop' ? 'Tabletop' : 'RoboLab'
  const success = r.benchmark_success
  const style = success == null ? '' : success ? 'success' : 'failure'
  return (
    <span
      title={
        success == null
          ? '직접 입력한 Tabletop 지시이거나 환경이 결과를 반환하기 전에 끝났습니다.'
          : '시뮬레이터가 원래 과제의 성공 조건을 검사한 결과입니다.'
      }
      className={`badge ${style}`}
    >
      {suite} 판정 · {success == null ? '없음' : success ? '성공' : '실패'}
    </span>
  )
}
export function Status({ r }: { r: Trial }) {
  const rating = r.rating && { success: '성공', failure: '실패' }[r.rating]
  const limit =
    r.stop_reason === 'turn_limit'
      ? '호출 한도 도달'
      : r.stop_reason === 'step_limit'
        ? '동작 한도 도달'
        : r.stop_reason === 'operator_link_lost'
          ? '연결 끊김으로 정지'
          : null
  return (
    <span className={`badge ${r.rating || r.status}`}>
      {rating && r.task && '수동 '}
      {rating || limit || phase[r.status] || r.status}
    </span>
  )
}
export function Empty({ children }: { children: ReactNode }) {
  return <div className="empty">{children}</div>
}
