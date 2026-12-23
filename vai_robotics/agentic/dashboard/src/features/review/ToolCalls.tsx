import { css } from '@emotion/react'
import { Wrench } from 'lucide-react'
import { useState } from 'react'
import { cameraLabel, media, sec } from '../../shared'
import type { ToolCall, Turn } from '../../types'
import { JsonPane } from './JsonPane'
import { EventList, ResearchResult } from './ResearchResult'

const views: Record<string, string> = { left: '좌측', right: '우측', wrist: '손목' }

const tools = css({
  display: 'grid',
  gridTemplateColumns: 'minmax(0,1fr)',
  gap: 6,
  margin: '9px 0',
  '& > div': {
    borderRadius: 10,
    padding: '10px 12px',
    background: '#fff',
    border: '1px solid var(--line)',
  },
  '& .inline': { flexWrap: 'wrap', gap: 7, fontSize: 12, color: 'var(--gray)' },
  '& .inline svg': { width: 14, height: 14, color: 'var(--violet)' },
  '& .tool-data': { display: 'block', marginTop: 6, lineHeight: 1.6, color: '#505a73', fontSize: 13 },
  '& pre': {
    color: '#30354b',
    fontSize: 12,
    lineHeight: 1.55,
    margin: '6px 0 0',
    whiteSpace: 'pre-wrap',
    background: '#f6f7fa',
    padding: '9px 11px',
    borderRadius: 7,
    maxHeight: 210,
    overflow: 'auto',
    overflowWrap: 'anywhere',
  },
  '& details': { marginTop: 6 },
  '& summary': { width: 'fit-content' },
  '& .json-pane': { marginTop: 8 },
  '& .json-pane .json-view': { height: 'auto', maxHeight: 240 },
  '& .tool-error': {
    display: 'block',
    color: 'var(--red, #b52c44)',
    background: '#fff2f3',
    borderRadius: 7,
    fontSize: 13,
    lineHeight: 1.55,
    padding: '8px 10px',
    overflowWrap: 'anywhere',
    marginTop: 6,
  },
  '& .returned': { display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 6 },
  '& .returned a': { flex: '1 1 90px', maxWidth: 170, fontSize: 12, overflowWrap: 'anywhere' },
  '& .returned img': {
    display: 'block',
    width: '100%',
    height: 86,
    objectFit: 'contain',
    borderRadius: 6,
    background: 'var(--soft)',
  },
})

type ToolTurn = Pick<
  Turn,
  'proposal' | 'plan' | 'actual' | 'tool_calls' | 'rejected' | 'decision' | 'feedback' | 'perception'
> & {
  executed_count?: number
}

function summaries(t: ToolTurn): ToolCall[] {
  if (t.tool_calls?.length) return t.tool_calls
  if (!t.proposal || typeof t.proposal !== 'object' || !('tool' in t.proposal)) return []
  const { tool, views, points, actions } = t.proposal as Record<string, unknown>
  if (typeof tool !== 'string') return []
  const count = Array.isArray(actions) ? actions.length : 0
  const cameras = Array.isArray(views) ? views.map(String) : []
  const probes = Array.isArray(points) ? points.length : 0
  const reached = t.executed_count ?? t.actual?.length
  const info = []
  if (count) info.push(`목표 ${count}개`)
  if (t.rejected) info.push('실행 전 거부')
  else if (tool === 'execute' && reached != null) info.push(`실행 ${reached}개`)
  else if (tool === 'preview' && t.plan?.preview)
    info.push(`검사 통과 · ${t.plan.preview.ticks}스텝 · ${sec(t.plan.preview.seconds)}`)
  else if (tool === 'finish') info.push('작업 종료')
  if (cameras.length) info.push(`요청한 카메라 ${cameras.map(cameraName).join(' · ')}`)
  if (probes) info.push(`깊이 ${probes}곳`)
  return [{ name: tool, arguments: { views, points, actions }, summary: info.join('  /  ') }]
}

function cameraName(id: string) {
  return views[id] ?? id
}

function failure(call: ToolCall) {
  if (!call.failed) return null
  if (call.interrupted) {
    return <strong className="tool-error">실험 중단 · {call.interrupted}</strong>
  }
  const result = call.result ?? ''
  const lines = result.split('\n')
  const cause =
    lines.findLast((line) => /^[\w.]*(?:Error|Exception|Interrupt|Exit)(?::|$)/.test(line)) ??
    lines.find((line) => line.trim() && !line.startsWith('['))
  const location = lines.findLast((line) => /File "<(?:cell \d+|policy)>", line \d+/.test(line))
  const number = location?.match(/line (\d+)/)?.[1]
  const cell = location?.match(/<cell (\d+)>/)?.[1]
  const where = number ? `Python ${number}행${cell ? ` (셀 ${cell})` : ''}` : '도구 실행 실패'
  const depthError = /no valid depth near|missing depth at/i
  const failed = call.events?.findLast((event) => depthError.test(event.error ?? ''))
  const args = failed?.arguments
  if (
    failed &&
    depthError.test(cause ?? '') &&
    Array.isArray(args) &&
    typeof args[0] === 'string' &&
    Number.isFinite(args[1]) &&
    Number.isFinite(args[2])
  ) {
    const depth = failed.depth
    return (
      <strong className="tool-error">
        {where} · {failed.name} · {cameraLabel(args[0])} ({args[1]}, {args[2]}) 주변에 유효한 깊이가
        없습니다.
        {depth && (
          <small className="tool-data">
            관측 {failed.capture} · {depth.source} · 화면 전체에서 깊이가 있는 픽셀{' '}
            {(depth.valid_depth_fraction * 100).toFixed(2)}%
          </small>
        )}
      </strong>
    )
  }
  const preview = call.events?.findLast((event) => event.name === 'ep.preview')?.result
  const rejected =
    preview &&
    typeof preview === 'object' &&
    'ok' in preview &&
    preview.ok === false &&
    'message' in preview &&
    typeof preview.message === 'string'
      ? preview.message
      : undefined
  const missing = cause?.match(/^KeyError: "no object '([^']+)'; perceived:/)
  return (
    <strong className="tool-error">
      {where} ·{' '}
      {missing
        ? `KeyError · 조회한 물체 목록에 ${missing[1]}이 없습니다.`
        : cause || '오류 반환값을 확인하세요.'}
      {rejected && <small className="tool-data">마지막 경로 검사에서 거절됨 · {rejected}</small>}
    </strong>
  )
}

function Arguments({ call }: { call: ToolCall }) {
  const [open, setOpen] = useState(false)
  return (
    <details onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary>호출 인자</summary>
      {open && (
        <JsonPane
          label={call.name}
          views={[
            { id: 'json', title: 'JSON', value: JSON.stringify(call.arguments, null, 2) },
            { id: 'raw', title: '텍스트', value: JSON.stringify(call.arguments) },
          ]}
        />
      )}
    </details>
  )
}

export function ToolCalls({ turn, id }: { turn: ToolTurn; id: string }) {
  const calls = summaries(turn)
  if (!calls.length) return null
  return (
    <div css={tools} className="tool-calls">
      <ResearchResult turn={turn} />
      {turn.perception?.map((v) => (
        <div key={v.image}>
          <b>집기 모델 · 동작 {v.step + 1}</b>
          <small className="tool-data">
            왼쪽부터 RGB-D 투영 영상, 집기 예측, 놓기 예측 · {sec(v.seconds)}
          </small>
          <a href={media({ id }, v.image)} target="_blank" rel="noreferrer">
            <img
              css={{ display: 'block', width: '100%', marginTop: 6, borderRadius: 6 }}
              loading="lazy"
              src={media({ id }, v.image)}
              alt={v.text}
            />
          </a>
          <small className="tool-data">{v.text}</small>
        </div>
      ))}
      {calls.map((call, i) => {
        const code = call.arguments?.code
        const number = i + 1
        return (
          <div key={call.id ?? `${call.name}-${number}`}>
            <div className="inline">
              <Wrench />{' '}
              {call.name.startsWith('saycan.') ||
              call.name.startsWith('cap.') ||
              call.name.startsWith('monologue.')
                ? '정책 단계'
                : '도구 호출'}{' '}
              {calls.length > 1 && number}
              <code>{call.name}</code>
              {call.elapsed_s != null && <span>{sec(call.elapsed_s)}</span>}
            </div>
            {failure(call)}
            {call.summary && <span className="tool-data">{call.summary}</span>}
            {call.output_images?.length ? (
              <div className="returned">
                {call.output_images.map((v) => {
                  const label = v.caption || (v.view === 'show' ? '표시 이미지' : cameraLabel(v.view))
                  const url = media({ id }, v.image)
                  return (
                    <a href={url} key={v.path} target="_blank" rel="noreferrer">
                      <img loading="lazy" src={url} alt={label} />
                      도구 반환 · {label} ↗
                    </a>
                  )
                })}
              </div>
            ) : (
              call.failed &&
              call.events?.some((e) => e.name === 'ep.observe' && e.result) &&
              !call.events?.some((e) => e.name === 'show') && (
                <small className="tool-data">관측값 수신 완료 · 이미지 표시 전에 실행 중단</small>
              )
            )}
            {typeof code === 'string' && <pre>{code}</pre>}
            {call.events && <EventList events={call.events} />}
            {call.result && !turn.decision && !turn.feedback && (
              <>
                <small className="tool-data">도구 반환값</small>
                <pre>{call.result}</pre>
              </>
            )}
            {call.arguments && <Arguments call={call} />}
          </div>
        )
      })}
    </div>
  )
}
