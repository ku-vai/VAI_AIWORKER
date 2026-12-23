import { ArrowUpRight } from 'lucide-react'
import { historySummary, Icon, Tick, title, useLab } from '../../shared'
import { ReferenceButton } from '../profiles/ReferenceButton'
import { study } from './library.styles'

type StudyListProps = {
  references?: boolean
  selected: string[]
  onToggle: (id: string) => void
  filter: string
}

export function StudyList({ selected, onToggle, filter, references }: StudyListProps) {
  const { catalog, models, s, model } = useLab()
  return catalog.studies
    .filter((st) => st.id === filter || filter === 'all')
    .map((st) => (
      <article css={study} className="study" key={st.id}>
        <div className="row">
          <h3>{st.label}</h3>
          <a className="link" href={st.source} target="_blank" rel="noreferrer">
            원문
            <ArrowUpRight />
          </a>
        </div>
        {references &&
          catalog.presets
            .filter((p) => p.study === st.id && p.reference_task)
            .map((p) => (
              <div className="stack tight" key={p.id}>
                <small>
                  {p.reference} · 원본 모델 {p.reference_model} · 시드 {p.reference_seed ?? 0}
                </small>
                <small>{p.differences}</small>
                <ReferenceButton p={p} />
              </div>
            ))}
        <div className="study-items">
          {catalog.presets
            .filter((p) => p.study === st.id)
            .map((p) => {
              const checked = selected.includes(p.id)
              return (
                <button
                  type="button"
                  key={p.id}
                  className="choice"
                  onClick={() => onToggle(p.id)}
                  aria-pressed={checked}
                >
                  <Icon preset={p} />
                  <div>
                    {title(p)}{' '}
                    <span className="effort">
                      {p.effort} · {historySummary(p, s.mode === 'real' ? [model] : models)}
                    </span>
                    <small>{p.description}</small>
                  </div>
                  <Tick checked={checked} />
                </button>
              )
            })}
        </div>
      </article>
    ))
}
