import { ArrowDown, Braces, MessageSquareText, Settings2 } from 'lucide-react'
import { useLayoutEffect, useRef, useState } from 'react'
import {
  AmpProgress,
  BenchmarkStatus,
  modelName,
  phase,
  setupName,
  taskName,
  useLab,
} from '../../shared'
import type { Trial } from '../../types'
import { type Selection, Thread, TurnInspector } from '../review'
import { chatPanel } from './chat.styles'

export function SessionChat({ records, close }: { records: Trial[]; close: () => void }) {
  const { s, presets } = useLab()
  const { live, busy } = s
  const container = useRef<HTMLDivElement>(null)
  const content = useRef<HTMLDivElement>(null)
  const [following, follow] = useState(true)
  const [selection, inspect] = useState<Selection | null>(null)
  const past = records.filter((r) => !busy || r.id !== live.id)
  const [visible, setVisible] = useState(6)
  const completed = past.slice(0, visible).reverse()
  const progress = busy
    ? [live.id, live.turn, live.phase, live.replies?.length].join('/')
    : records[0]?.id
  useLayoutEffect(() => {
    const el = container.current
    if (!following || !el || !progress || selection || !content.current) return
    const stick = () => {
      el.scrollTop = el.scrollHeight
    }
    stick()
    const resize = new ResizeObserver(stick)
    resize.observe(content.current)
    return () => resize.disconnect()
  }, [progress, following, selection])
  function viewTurn(number: number) {
    if (live.id) inspect({ id: live.id, number })
  }
  return (
    <aside className="panel live-thread" css={chatPanel} aria-label="세션 대화">
      {selection && (
        <TurnInspector key={selection.id + selection.number} selection={selection} change={inspect} />
      )}
      <header className="row" hidden={!!selection}>
        <h2 className="inline">
          <MessageSquareText />
          세션 대화
        </h2>
        {busy ? (
          <span className="muted">
            {modelName(live.model)} {live.persistent && <em>Codex 대화 유지</em>}
          </span>
        ) : (
          <button type="button" className="link accent" onClick={close}>
            <Settings2 />
            실행 설정
          </button>
        )}
      </header>
      <div
        className="scroll-chat"
        ref={container}
        role="log"
        aria-label="지시와 추론 내역"
        hidden={!!selection}
        onScroll={(e) => {
          const el = e.currentTarget
          if (!selection) follow(el.scrollHeight - el.clientHeight - el.scrollTop < 32)
        }}
      >
        <div ref={content}>
          {past.length > visible && (
            <button type="button" className="link accent" onClick={() => setVisible(visible + 6)}>
              이전 대화 더 보기 · {past.length - visible}회 남음
            </button>
          )}
          {completed.map((r) => (
            <div key={r.id} className="episode">
              <small className="muted">
                {r.task && `${taskName(r.task)} · `}
                {setupName(r, presets)} · {modelName(r.model)}
                {r.limits && ` · 호출 ${r.turns.length} / ${r.limits.turns}회`}
              </small>
              <Thread r={r} select={(number) => inspect({ id: r.id, number })} />
              <AmpProgress trial={r} />
              {r.error && <p className="red">{r.error}</p>}
              {r.stop_reason === 'turn_limit' && (
                <small className="muted">
                  호출 한도 {r.limits?.turns}회에 도달해 실행을 마쳤습니다.
                </small>
              )}
              {r.stop_reason === 'step_limit' && r.mode === 'real' && (
                <small className="muted">
                  전체 동작 한도 {r.limits?.steps}개에 도달해 실행을 마쳤습니다.
                </small>
              )}
              {r.stop_reason === 'operator_stop' && <small>작업자가 실물 실행을 중지했습니다.</small>}
              <BenchmarkStatus r={r} />
            </div>
          ))}
          {busy && (
            <>
              <Thread live={live} select={viewTurn} />
              <div className="row thinking">
                <span className="inline">
                  <i className="dot" />
                  {live.turn && `추론 ${live.turn}${live.limits ? ` / ${live.limits.turns}` : ''} · `}
                  {phase[live.phase ?? 'starting']}
                </span>
                {live.turn && live.turn > (live.replies?.length ?? 0) && (
                  <button type="button" className="link accent" onClick={() => viewTurn(live.turn ?? 1)}>
                    <Braces />
                    프롬프트 보기
                  </button>
                )}
              </div>
            </>
          )}
        </div>
      </div>
      {!following && !selection && (
        <button type="button" className="latest" onClick={() => follow(true)}>
          <ArrowDown />
          최신 대화
        </button>
      )}
    </aside>
  )
}
