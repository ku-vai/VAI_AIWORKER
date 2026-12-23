import { css } from '@emotion/react'
import type { ToolCall, Turn } from '../../types'

const scores = css({
  fontSize: 12,
  display: 'grid',
  gap: 6,
  minWidth: 0,
  '& .list': { overflow: 'auto', maxHeight: 240 },
  '& table': { borderCollapse: 'collapse', width: '100%' },
  '& td, & th': {
    fontWeight: 400,
    padding: '5px 4px',
    textAlign: 'right',
    borderBottom: '1px solid var(--line)',
  },
  '& th': { whiteSpace: 'nowrap', color: 'var(--gray)' },
  '& td:first-of-type, & th:first-of-type': { textAlign: 'left', overflowWrap: 'anywhere' },
  '& .selected': { background: 'var(--tint)', color: 'var(--violet)' },
  '& .chosen': { fontWeight: 600, overflowWrap: 'anywhere' },
})
function score(x: number) {
  return x > 0 && x < 0.001 ? x.toExponential(2) : +x.toFixed(3)
}
export function ResearchResult({ turn }: { turn: Pick<Turn, 'decision' | 'feedback'> }) {
  const d = turn.decision
  const fb = turn.feedback
  if (fb)
    return (
      <div css={scores}>
        <b>다음 계획에 전달할 피드백</b>
        {fb.mode === 'objects' && <span>추가 피드백 없음</span>}
        {fb.success != null && <span>직전 동작 · {fb.success ? '성공' : '실패'}</span>}
        {fb.achieved && <span>현재 달성한 목표 {fb.achieved.length}개</span>}
        {fb.achieved?.map((text) => (
          <span key={text}>{text}</span>
        ))}
      </div>
    )
  if (!d) return null
  const rows = [...d.candidates].sort((a, b) => b.score - a.score)
  const best = rows.find((x) => x.option === d.selected)
  return (
    <div css={scores}>
      <b>SayCan · {d.scoring === 'logprobs' ? '토큰 확률' : '모델 점수'}</b>
      <div className="chosen">{d.selected ?? '선택 가능한 동작 없음'}</div>
      {best && (
        <span>
          언어 {score(best.language)} · 실행 가능성 {score(best.affordance)} · 최종 {score(best.score)}
        </span>
      )}
      <details>
        <summary>후보 점수 {rows.length}개</summary>
        <div className="list">
          <table>
            <thead>
              <tr>
                <th>후보</th>
                <th>언어</th>
                <th>가능성</th>
                <th>최종</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((x) => (
                <tr key={x.option} className={x === best ? 'selected' : ''}>
                  <td>{x.option.replace('robot.pick_and_place', '')}</td>
                  <td>{score(x.language)}</td>
                  <td>{score(x.affordance)}</td>
                  <td>{score(x.score)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <small>최종 점수는 가장 높은 값이 1이 되도록 정규화합니다.</small>
      </details>
    </div>
  )
}

export function EventList({ events }: { events: NonNullable<ToolCall['events']> }) {
  return (
    <div css={scores}>
      <details>
        <summary>프로그램이 호출한 함수 {events.length}개</summary>
        <div className="list">
          {events.map((event, i) => {
            const n = i + 1
            return (
              <details key={event.name + n}>
                <summary>
                  {n}. {event.name}
                  {event.error ? ' · 오류' : ''}
                </summary>
                <pre>{JSON.stringify(event, null, 2)}</pre>
              </details>
            )
          })}
        </div>
      </details>
      <span>{[...new Set(events.map((v) => v.name))].join(' · ')}</span>
    </div>
  )
}
