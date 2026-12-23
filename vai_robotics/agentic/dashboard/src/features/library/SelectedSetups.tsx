import { ArrowRight } from 'lucide-react'
import { Icon, title, useLab } from '../../shared'

type SelectedProps = { selected: string[]; onToggle: (id: string) => void }

export function SelectedSetups({ selected, onToggle }: SelectedProps) {
  const { go, setDialog, s, presets } = useLab()
  return (
    <section className="panel padded stack">
      <h2>
        선택한 정책 <em>{selected.length}</em>
      </h2>
      <div className="selected-list">
        {selected.map((id) => (
          <button
            type="button"
            key={id}
            className="row plain"
            onClick={() => onToggle(id)}
            aria-label={`${title(presets[id], id)} 선택 해제`}
          >
            <span className="inline">
              <Icon preset={presets[id]} small />
              {title(presets[id], id)}
            </span>
            ×
          </button>
        ))}
      </div>
      {s.mode === 'real' ? (
        <button type="button" className="primary" disabled={s.busy} onClick={() => go('lab')}>
          실물 단일 실행 설정 <ArrowRight />
        </button>
      ) : !s.supports_policies ? (
        <>
          <p>
            새 세션에서 Tabletop, 티셔츠 조작 또는 RoboLab을 선택하면 연구 정책을 비교할 수 있습니다.
          </p>
          <button
            type="button"
            className="primary"
            disabled={s.busy}
            onClick={() => setDialog('session')}
          >
            새 세션 설정
            <ArrowRight />
          </button>
        </>
      ) : (
        <button
          type="button"
          className="primary"
          disabled={!selected.length || s.busy}
          onClick={() => go('batch')}
        >
          비교 실험 설정
          <ArrowRight />
        </button>
      )}
    </section>
  )
}
