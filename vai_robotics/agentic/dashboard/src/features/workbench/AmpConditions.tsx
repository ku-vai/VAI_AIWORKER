import { css } from '@emotion/react'
import { Aperture, CircleAlert, CircleCheck } from 'lucide-react'
import { useState } from 'react'
import { ampConditions, api, cameraLabel, useLab } from '../../shared'
import type { Preset } from '../../types'

const conditions = css({
  display: 'grid',
  gap: 7,
  minWidth: 0,
  '& legend': { fontSize: 13, fontWeight: 600, marginBottom: 7 },
  '& .options': {
    display: 'grid',
    gridTemplateColumns: '0.7fr 0.9fr 1.16fr 1.35fr',
    gap: 3,
    background: 'var(--soft)',
    borderRadius: 10,
    padding: 4,
  },
  '& button': {
    padding: '9px 2px',
    fontSize: 12,
    letterSpacing: '-.02em',
    fontVariantNumeric: 'tabular-nums',
    whiteSpace: 'nowrap',
    borderColor: 'transparent',
    background: 'transparent',
    boxShadow: 'none',
    color: 'var(--gray)',
  },
  '& button[aria-pressed=true]': {
    color: 'var(--violet)',
    borderColor: '#dcd5ff',
    background: 'white',
    fontWeight: 700,
    boxShadow: '0 1px 3px #32298a12',
  },
  '& small': { fontSize: 12, lineHeight: 1.5, color: 'var(--gray)', wordBreak: 'keep-all' },
  '@media(max-width:380px)': { '& .options': { gridTemplateColumns: '1fr 1fr' } },
})

export function AmpConditions() {
  const { catalog, policy, setPolicy } = useLab()
  return (
    <fieldset css={conditions}>
      <legend>AMP1 관측 조건</legend>
      <div className="options">
        {ampConditions(catalog.presets).map((p) => (
          <button
            key={p.id}
            type="button"
            aria-pressed={p.id === policy}
            title={p.description}
            onClick={() => setPolicy(p.id)}
          >
            {p.condition}
          </button>
        ))}
      </div>
      <small>C 카메라 보정값 · D 깊이 · T 물체 분할과 추적 도구</small>
    </fieldset>
  )
}

interface Inspection {
  ok: boolean
  feedback?: string
  cameras: Record<
    string,
    { width: number; height: number; source: string; valid_depth_fraction?: number }
  >
  errors: Record<string, string>
  perception?: boolean
  objects?: number
  arm_mask?: boolean
  table_z_m?: number
}

const diagnostic = css({
  marginTop: 12,
  '& .readings': {
    marginTop: 8,
    display: 'grid',
    gap: 5,
    fontSize: 12,
    lineHeight: 1.5,
    wordBreak: 'keep-all',
    overflowWrap: 'anywhere',
  },
  '& .state': { display: 'flex', alignItems: 'center', gap: 5, fontWeight: 600 },
  '& .state svg': { width: 15, height: 15 },
  '& .problem': { color: 'var(--red)' },
  '& .ready': { color: '#137056' },
  '& .guide': {
    fontSize: 12,
    display: 'block',
    marginTop: 5,
    lineHeight: 1.5,
    color: 'var(--gray)',
    wordBreak: 'keep-all',
  },
})

export function SensorCheck({ preset, wrists }: { preset: Preset; wrists: string[] }) {
  const { s, offline } = useLab()
  const [result, setResult] = useState<Inspection>()
  const [checking, setChecking] = useState(false)
  async function inspect() {
    if (checking || s.busy) return
    setChecking(true)
    setResult(undefined)
    try {
      setResult(
        await api<Inspection>('amp1/sensors', {
          session: s.session,
          preset: preset.id,
          wrist_cameras: wrists,
        }),
      )
    } catch (error) {
      setResult({
        ok: false,
        errors: { sensor: error instanceof Error ? error.message : String(error) },
        cameras: {},
      })
    } finally {
      setChecking(false)
    }
  }
  return (
    <div css={diagnostic}>
      <button
        type="button"
        className="link accent"
        disabled={checking || offline || s.busy}
        onClick={inspect}
      >
        <Aperture />
        {checking ? '센서 확인 중…' : '센서 확인'}
      </button>
      <small className="guide">
        {preset.depth
          ? '선택한 카메라 모두에 수치 깊이가 필요합니다. 헤드는 좌우 영상으로 깊이를 추정할 수 있습니다.'
          : '모델 호출이나 로봇 이동 없이 선택한 카메라를 확인합니다.'}
      </small>
      <div aria-live="polite">
        {result && (
          <div className="readings">
            <span className={result.ok ? 'state ready' : 'state problem'}>
              {result.ok ? <CircleCheck /> : <CircleAlert />}
              {result.ok ? '관측 확인 완료' : '관측을 준비할 수 없습니다'}
            </span>
            {Object.entries(result.cameras).map(([key, c]) => (
              <span key={key}>
                {cameraLabel(key)} · {c.width}×{c.height} · {c.source}
                {c.valid_depth_fraction != null &&
                  ` · 유효 깊이 ${(100 * c.valid_depth_fraction).toFixed(1)}%`}
              </span>
            ))}
            {result.perception && (
              <>
                <span>
                  물체 후보 {result.objects}개 · 작업면 {result.table_z_m} m ·{' '}
                  {result.arm_mask ? '팔 제외' : '팔 위치 미확인'}
                </span>
                <small className="guide">
                  추정 깊이에 잡음이 있거나 물체가 얇으면 물체를 나누거나 놓칠 수 있습니다.
                </small>
              </>
            )}
            {!result.feedback ? null : result.feedback === 'ready' ? (
              <span>SG2 상태 수신 확인 · 동작 검사는 실행 시 진행</span>
            ) : (
              <span className="problem">
                {result.feedback === 'occupied'
                  ? '다른 제어기가 SG2를 사용 중입니다.'
                  : `SG2 상태 미수신 (${result.feedback}) · 실물 실행 전 inbound와 outbound를 확인하세요.`}
              </span>
            )}
            {Object.entries(result.errors).map(([key, error]) => (
              <span key={key} className="problem">
                {key === 'sensor' || key === 'sync' ? '' : `${cameraLabel(key)} · `}
                {error}
              </span>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}
