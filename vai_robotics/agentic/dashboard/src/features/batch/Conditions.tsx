import { Plus, Settings2 } from 'lucide-react'
import { useState } from 'react'
import {
  ampConditions,
  environment,
  historySummary,
  Icon,
  Modal,
  Tabs,
  Tick,
  title,
  toggle,
  useLab,
} from '../../shared'
import { StudyList } from '../library'
import { sessionChoice } from './batch.styles'

const short: Record<string, string> = {
  direct: '관측 3시점 · 연속 동작',
  agentic: '전체 이력 · 목표별 실행',
  amp1: '보정값 · 깊이 · 물체 인식',
  'amp1-rgbd': '보정값 · 깊이',
  'amp1-calibrated': '카메라 보정값',
  'amp1-rgb': 'RGB 관측',
}

export function Conditions({ open }: { open: () => void }) {
  const { s, setups, setSetups, presets, models, catalog } = useLab()
  const amp = ampConditions(catalog.presets).map((p) => p.id)
  const tabletop = s.scene === 'tabletop'
  const quick = tabletop
    ? ['saycan', 'inner-monologue', 'code-as-policies']
    : ['direct', 'agentic', 'amp1']
  const options = [...new Set([...quick, ...setups])]
  return (
    <>
      <div className="row">
        <b>
          비교할 정책 <em>{setups.length}</em>
        </b>
        <button type="button" className="link accent" onClick={open}>
          <Plus />
          정책 추가
        </button>
      </div>
      {amp.length === 4 && (
        <button
          type="button"
          className="link accent"
          disabled={amp.every((id) => setups.includes(id))}
          onClick={() => setSetups([...setups.filter((id) => !amp.includes(id)), ...amp])}
        >
          <Plus />
          AMP1 관측 조건 4개 추가
        </button>
      )}
      <div className="stack tight quick">
        {options.map((id) => {
          const p = presets[id],
            checked = setups.includes(id)
          return (
            <button
              type="button"
              className="choice"
              key={id}
              aria-pressed={checked}
              onClick={() => setSetups(toggle(setups, id))}
            >
              <Icon preset={p} />
              <div>
                {title(p, id)}
                {p && <span className="history">{historySummary(p, models)}</span>}
                <small>
                  {id === 'manual'
                    ? `${environment(s)} · 기본 제어`
                    : tabletop
                      ? p?.description
                      : short[id] || p?.description}
                </small>
              </div>
              <Tick checked={checked} />
            </button>
          )
        })}
      </div>
    </>
  )
}

export function ConditionPicker({ close }: { close: () => void }) {
  const { s, setups, setSetups, catalog } = useLab()
  const [draft, setDraft] = useState(setups)
  const [filter, setFilter] = useState('all')
  const choose = (id: string) => setDraft(toggle(draft, id))
  return (
    <Modal
      size="medium"
      title="정책 프리셋 선택"
      close={close}
      footer={
        <>
          <button type="button" className="link" onClick={() => setDraft([])}>
            선택 지우기
          </button>
          <button
            type="button"
            className="primary"
            disabled={!draft.length}
            onClick={() => {
              setSetups(draft)
              close()
            }}
          >
            {draft.length}개 적용
          </button>
        </>
      }
    >
      <Tabs
        items={[['all', '전체'], ...catalog.studies.map<[string, string]>((x) => [x.id, x.label])]}
        value={filter}
        onChange={setFilter}
        label="연구 필터"
      />
      {filter === 'all' && s.scene !== 'tabletop' && (
        <button
          type="button"
          css={sessionChoice}
          className="choice session-choice"
          aria-pressed={draft.includes('manual')}
          onClick={() => choose('manual')}
        >
          <Settings2 />
          <div>
            직접 설정<small>{environment(s)}의 기본 제어와 세션 입력을 사용합니다.</small>
          </div>
          <Tick checked={draft.includes('manual')} />
        </button>
      )}
      <StudyList selected={draft} onToggle={choose} filter={filter} />
    </Modal>
  )
}
