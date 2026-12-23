import { ArrowLeft, ChevronLeft, ChevronRight } from 'lucide-react'
import { useLab } from '../../shared'
import { inspector } from './observation.styles'
import { type Selection, TurnDetail } from './TurnDetail'

interface Props {
  selection: Selection
  change: (v: Selection | null) => void
}
export function TurnInspector({ selection, change }: Props) {
  const { id, number } = selection
  const { s, records } = useLab()
  const current = s.busy && s.live.id === id
  const count = (current ? s.live.turn : records.find((r) => r.id === id)?.turns.length) ?? number
  const active = current && number === count
  const phase = active ? s.live.phase : undefined
  return (
    <section css={inspector} className="turn-detail">
      <header className="row">
        <button className="link accent" type="button" onClick={() => change(null)}>
          <ArrowLeft />
          대화
        </button>
        <b>
          추론 {number} / {count}
        </b>
        <div className="inline">
          <button
            type="button"
            className="icon"
            aria-label="이전 추론"
            disabled={number <= 1}
            onClick={() => change({ id, number: number - 1 })}
          >
            <ChevronLeft />
          </button>
          <button
            type="button"
            className="icon"
            aria-label="다음 추론"
            disabled={number >= count}
            onClick={() => change({ id, number: number + 1 })}
          >
            <ChevronRight />
          </button>
        </div>
      </header>
      <div className="contents">
        <TurnDetail
          key={`${id}-${number}`}
          id={id}
          number={number}
          phase={phase}
          revision={active ? s.live.tool_revision : undefined}
        />
      </div>
    </section>
  )
}
