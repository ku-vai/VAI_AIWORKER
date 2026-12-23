import { Braces, Play } from 'lucide-react'
import { useEffect, useRef } from 'react'
import { modelName, sec } from '../../shared'
import type { Action, Live, Trial, Turn } from '../../types'
import { ObservationPreview } from './ObservationImages'
import { TurnDetail } from './TurnDetail'
import { actionList, thread } from './thread.styles'

function point(p: number[]) {
  return `${p
    .slice(0, 3)
    .map((n) => +n.toFixed(2))
    .join(', ')} mm · ${p[3]}%`
}
function explain(a: Action) {
  if ('kind' in a && a.kind === 'droid_joints' && a.values) {
    return `목표 관절 [${a.values
      .slice(0, 7)
      .map((v) => +v.toFixed(4))
      .join(', ')}] rad · 그리퍼 ${a.values[7] > 0.5 ? '닫기' : '열기'}`
  }
  if ('left' in a) return `왼손 ${point(a.left)} / 오른손 ${point(a.right)} / ${sec(a.seconds)}`
  if (a.kind === 'hold') return `자세 유지 · ${sec(a.seconds)}`
  if (a.kind === 'tcp' && a.targets) {
    const goals = Object.entries(a.targets).map(([hand, p]) => {
      const xyz = p.slice(0, 3).map((v) => +(v * 1000).toFixed(1))
      const rotation = p.slice(3, 7).map((v) => +v.toFixed(4))
      return `${hand === 'left' ? '왼손' : '오른손'} TCP [${xyz.join(', ')}] mm · 회전 [w,x,y,z] [${rotation.join(', ')}] · 닫힘 ${Math.round(p[7] * 100)}%`
    })
    return `${goals.join(' / ')} · 요청 ${sec(a.seconds)}`
  }
  if (a.kind === 'pick_place') return `${a.pick} → ${a.place}`
  if (a.kind === 'droid_pose' && a.values) {
    const v = a.values.map((n) => +n.toFixed(5))
    return `목표 [${v.slice(0, 3).join(', ')}] m · 자세 [w, x, y, z] [${v.slice(3, 7).join(', ')}] · 그리퍼 ${v[7] > 0.5 ? '닫기' : '열기'}`
  }
  if (a.kind === 'droid' && a.values) {
    const v = a.values
    return `이동 [${v.slice(0, 3).join(', ')}] m · 회전 [${v.slice(3, 6).join(', ')}] rad · 그리퍼 ${v[6] > 0.5 ? '닫기' : '열기'}`
  }
  const hand = a.hand === 'left' ? '왼손' : a.hand === 'right' ? '오른손' : '양손'
  const values = (a.values || []).join(', ')
  const desc: Record<string, string> = {
    move: `이동 [${values}] mm`,
    rotate: `회전 [${values}] °`,
    grip: `그리퍼 ${values}% 닫힘`,
    restore: '초기 자세 복귀',
    sleeves: '소매 접기',
    hem: '밑단 접기',
  }
  return `${hand} ${desc[a.kind] || a.kind}`
}
export function Actions({ actions, actual }: { actions: Action[]; actual?: Turn['actual'] }) {
  return (
    <ol css={actionList} className="action-list">
      {actions.map((a, i) => {
        const result = actual?.[i]
        const step = i + 1
        return (
          <li key={`waypoint-${step}`}>
            {explain(a)}
            {result && 'fingertips' in result && (
              <small>
                손끝 위치 · 왼손 {point(result.fingertips.left)} / 오른손{' '}
                {point(result.fingertips.right)} · 파지 {result.held?.join(', ') || '없음'}
              </small>
            )}
            {result && 'ee_pos' in result && (
              <small>
                {result.step}스텝 · 도달 [{result.ee_pos.map((n) => n.toFixed(4)).join(', ')}] m · 그리퍼
                닫힘 {Math.round(100 * result.q[7])}%
              </small>
            )}
          </li>
        )
      })}
    </ol>
  )
}
function liveTurns(live: Live) {
  let start = 0
  return (
    live.replies?.map((t) => {
      const actions = live.actions?.slice(start, start + t.count) || []
      start += t.count
      return {
        tool: t.tool,
        plan: { message: t.message, actions, preview: t.preview },
        model_s: t.model_s,
        rejected: t.rejected,
      }
    }) || []
  )
}
type Props = {
  r?: Trial
  live?: Live
  select?: (turn: number) => void
  seek?: (v: number) => void
  motion?: boolean
  time?: number
  expanded?: number
}
export function Thread({ r, live, select, seek, motion, time, expanded }: Props) {
  const active = useRef<HTMLElement>(null)
  useEffect(() => {
    const item = active.current
    const panel = item?.closest('.scroll-chat')
    if (!item || !panel) return
    // Wait until the parent dialog has opened, including direct links to later turns.
    const frame = requestAnimationFrame(() => {
      const offset = item.getBoundingClientRect().top - panel.getBoundingClientRect().top
      if (getComputedStyle(panel).overflowY === 'visible') {
        if (expanded !== 1) item.scrollIntoView({ block: 'start' })
      } else {
        panel.scrollTop = expanded === 1 ? 0 : panel.scrollTop + offset
      }
    })
    return () => cancelAnimationFrame(frame)
  }, [expanded])
  const id = r?.id ?? live?.id
  const turns: Turn[] = live ? liveTurns(live) : r?.turns || []
  const pending = live?.turn && live.turn > turns.length ? live.turn : 0
  if (pending) turns.push({})
  let offset = 0
  return (
    <div css={thread} className="thread">
      <div className="question">{r?.instruction || live?.instruction}</div>
      {turns.map((t, i) => {
        const number = i + 1
        const open = expanded === number
        const targets = t.plan?.actions || []
        const start = offset
        offset += targets.length
        const spans = r?.spans.filter((span) => span.step >= start && span.step < offset) || []
        const first = spans[0],
          last = spans.at(-1)
        const from = first ? (motion ? first.motion_start : first.start) : 0
        const end = last ? (motion ? last.motion_start + last.end - last.start : last.end) : 0
        const playing = time != null && from <= time && time < end
        const tool =
          t.proposal && typeof t.proposal === 'object' && 'tool' in t.proposal
            ? String(t.proposal.tool)
            : t.tool
        return (
          <article
            key={`${id}-turn-${number}`}
            ref={open ? active : undefined}
            data-expanded={open}
            className={playing ? 'reply active' : 'reply'}
          >
            <div className="row">
              <small>
                {modelName(r?.model || live?.model)} · 추론 {number} ·{' '}
                {pending === number ? '응답 대기 중' : sec(t.model_s)}
              </small>
              {select && pending !== number && (
                <button
                  className="link accent"
                  type="button"
                  aria-expanded={expanded === undefined ? undefined : open}
                  onClick={() => select(open ? 0 : number)}
                >
                  <Braces />
                  {open ? '입출력 접기' : '입출력'}
                </button>
              )}
            </div>
            {id && !open && (
              <ObservationPreview
                id={id}
                number={number}
                stage={
                  live && number === live.turn
                    ? `${pending === number ? 'input' : 'reply'}-${live.tool_revision ?? 0}`
                    : 'saved'
                }
              />
            )}
            {pending !== number && (!tool || t.plan?.message || t.rejected_message) && (
              <p>{t.plan?.message || t.rejected_message || '저장된 응답이 없습니다.'}</p>
            )}
            {t.rejected && <small className="red">실행 전 거부 · {t.rejected}</small>}
            {t.plan?.preview && <small>미리보기 통과 · {t.plan.preview.ticks}스텝</small>}
            {first && seek && (
              <button className="link" type="button" onClick={() => seek(from)}>
                <Play />
                {sec(from)}부터 · {sec(end - from)} 재생
              </button>
            )}
            {!!t.plan?.clamped_steps?.length && (
              <small>스텝 제한 적용 · {t.plan.clamped_steps.join(', ')}번 목표</small>
            )}
            {targets.length > 0 && (
              <details>
                <summary>동작 {targets.length}개</summary>
                <Actions actions={targets} actual={t.actual} />
              </details>
            )}
            {open && r && <TurnDetail id={r.id} number={number} />}
          </article>
        )
      })}
    </div>
  )
}
