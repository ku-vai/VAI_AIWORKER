import { SlidersHorizontal } from 'lucide-react'
import { useState } from 'react'
import { useLab } from '../../shared'
import type { Preset } from '../../types'
import { Editor } from './Editor'
import { brief } from './profile.styles'
import { ReferenceButton } from './ReferenceButton'
import { display, effective, summary } from './values'
export function SingleProfile({ p }: { p: Preset }) {
  const {
    s,
    drafts,
    setDrafts,
    setVariants,
    setSetups,
    setModels,
    model,
    setRepeats,
    setSeedCount,
    setSavedOrder,
    setExtraTasks,
    go,
  } = useLab()
  const [editing, edit] = useState(false)
  const values = drafts[p.id] ?? {}
  const count = Object.keys(values).length
  function pair() {
    setSetups([p.id])
    setVariants([{ preset: p.id, settings: values }])
    setModels([model])
    setRepeats(1)
    setSeedCount(1)
    setSavedOrder([])
    setExtraTasks([])
    go('batch')
  }
  return (
    <div css={brief}>
      <div className="row">
        <b>{count ? `변경 설정 · ${count}개` : '기준 설정'}</b>
        <button type="button" className="link accent" onClick={() => edit(true)}>
          <SlidersHorizontal />
          설정 편집
        </button>
      </div>
      {count > 0 && <span className="changes">{summary(p, values)}</span>}
      <small>{effective(p, values, model)}</small>
      {p.controls?.skill && (
        <small>
          집기 정책 · {values.skill === 'poses' ? '시뮬레이터 물체 좌표' : 'CLIP + Transporter · RGB-D'}
        </small>
      )}
      {p.controls?.motion && (
        <small>
          집기 동작 · {display(p.controls.motion, values.motion ?? p.controls.motion.default)}
        </small>
      )}
      <details>
        <summary>원본과의 차이</summary>
        <p>
          {p.reference} · {p.reference_model} · 기준 시드 {p.reference_seed ?? 0}
        </p>
        <p>{p.differences}</p>
        <a className="accent" href={p.source} target="_blank" rel="noreferrer">
          연구 원문 보기 ↗
        </a>
      </details>
      <div className="actions">
        {count > 0 && (
          <button
            type="button"
            className="link"
            onClick={() => setDrafts((old) => ({ ...old, [p.id]: {} }))}
          >
            기준 복원
          </button>
        )}
        {count > 0 && s.mode === 'sim' && (
          <button type="button" className="link accent" onClick={pair}>
            기준과 1:1 비교
          </button>
        )}
        {(!s.task || s.task !== p.reference_task || s.seed !== (p.reference_seed ?? 0)) && (
          <ReferenceButton p={p} />
        )}
      </div>
      {editing && <Editor p={p} value={values} close={() => edit(false)} />}
    </div>
  )
}
