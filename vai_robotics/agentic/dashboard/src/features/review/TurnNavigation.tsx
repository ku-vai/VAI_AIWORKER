import { ChevronLeft, ChevronRight } from 'lucide-react'
import type { Turn } from '../../types'

type Props = { turns: Turn[]; expanded: number; select: (turn: number) => void }
export function TurnNavigation({ turns, expanded, select }: Props) {
  if (!turns.length) return <p className="muted">저장된 모델 호출이 없습니다.</p>
  return (
    <div className="row turn-nav">
      <b>대화 · {turns.length}턴</b>
      <div className="inline">
        <button
          type="button"
          aria-label="이전 추론"
          className="icon"
          onClick={() => select(expanded - 1)}
          disabled={expanded <= 1}
        >
          <ChevronLeft />
        </button>
        <select aria-label="추론 선택" value={expanded} onChange={(e) => select(+e.target.value)}>
          <option value={0}>모두 접기</option>
          {turns.map((t, i) => {
            const n = i + 1
            const label = t.rejected
              ? '거부'
              : t.plan?.actions?.length
                ? `동작 ${t.plan.actions.length}개`
                : t.plan?.preview
                  ? '미리보기'
                  : ''
            return (
              <option value={n} key={`turn-${n}`}>
                추론 {n}
                {label && ` · ${label}`}
              </option>
            )
          })}
        </select>
        <button
          type="button"
          aria-label="다음 추론"
          className="icon"
          onClick={() => select(expanded + 1)}
          disabled={expanded >= turns.length}
        >
          <ChevronRight />
        </button>
      </div>
    </div>
  )
}
