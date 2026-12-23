import { useState } from 'react'
import { Modal, useLab } from '../../shared'
import type { Preset, Settings } from '../../types'
import { Parameter } from './Parameter'
import { brief, form } from './profile.styles'
import { Saved } from './Saved'
import { activeControl, changes, effective, equal, invalid, summary, unsupported } from './values'

type Props = { p: Preset; value: Settings; batchIndex?: number; close: () => void }
export function Editor({ p, value, batchIndex, close }: Props) {
  const { s, variants, setVariants, model, models, setDrafts } = useLab()
  const [settings, set] = useState<Settings>(value)
  const batch = batchIndex !== undefined
  const selected = batch ? models : [model]
  const delta = changes(p, settings)
  const variant = { preset: p.id, settings: delta }
  const duplicate = batch && variants.some((v, i) => i !== batchIndex && equal(v, variant))
  const issue = invalid(p, delta)
    ? '범위와 숫자 단위를 확인하세요.'
    : unsupported(delta, selected)
      ? '이 방식에는 /completions API를 지원하는 모델이 필요합니다.'
      : batch && !Object.keys(delta).length
        ? '기준과 비교할 항목을 하나 이상 바꾸세요.'
        : duplicate
          ? '이미 추가한 실험 조건입니다.'
          : ''
  function apply() {
    if (issue) return
    if (batch)
      setVariants((old) =>
        batchIndex < 0 ? [...old, variant] : old.map((v, i) => (i === batchIndex ? variant : v)),
      )
    else setDrafts((old) => ({ ...old, [p.id]: delta }))
    close()
  }
  return (
    <Modal
      title={`${p.label} · 실험 설정`}
      size="medium"
      close={close}
      footer={
        <>
          <button className="link accent" type="button" onClick={() => set({})}>
            기준으로 복원
          </button>
          <button type="button" className="primary" disabled={!!issue} onClick={apply}>
            {batchIndex === -1 ? '비교 조건 추가' : '설정 적용'}
          </button>
        </>
      }
    >
      <div css={form}>
        <div css={brief}>
          <b>{p.reference}</b>
          <small>원본 모델 · {p.reference_model}</small>
          <p>{p.differences}</p>
          <p>{effective(p, settings, selected[0] ?? '')}</p>
          <a className="accent" href={p.source} target="_blank" rel="noreferrer">
            연구 원문 보기 ↗
          </a>
        </div>
        <Saved p={p} scene={s.scene} values={delta} load={set} />
        {Object.entries(p.controls ?? {})
          .filter(([key]) => activeControl(key, settings))
          .map(([key, field]) => (
            <Parameter
              key={key}
              field={field}
              value={settings[key] ?? field.default}
              change={(v) => set((old) => ({ ...old, [key]: v }))}
            />
          ))}
        <div css={brief} aria-live="polite">
          <b>기준 대비 변경 {Object.keys(delta).length}개</b>
          {issue ? <span className="red">{issue}</span> : <small>{summary(p, delta)}</small>}
        </div>
      </div>
    </Modal>
  )
}
