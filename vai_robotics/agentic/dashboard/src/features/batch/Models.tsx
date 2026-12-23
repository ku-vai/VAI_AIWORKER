import { Boxes, ChevronDown, Minus, Plus } from 'lucide-react'
import { useState } from 'react'
import { Modal, modelName, Tick, toggle, useLab } from '../../shared'
import { modelLine } from './models.styles'

export function Models({ open }: { open: () => void }) {
  const { models, repeats, setRepeats } = useLab()
  return (
    <div css={modelLine} className="model-line">
      <div>
        <b>모델</b>
        <button type="button" className="select row" onClick={open}>
          <span>
            {modelName(models[0])}
            {models.length > 1 ? ` 외 ${models.length - 1}개` : ''}
          </span>
          <ChevronDown />
        </button>
      </div>
      <div>
        <b>반복 횟수</b>
        <div className="counter">
          <button
            type="button"
            className="icon plain"
            aria-label="반복 줄이기"
            disabled={repeats <= 1}
            onClick={() => setRepeats(repeats - 1)}
          >
            <Minus />
          </button>
          <span>{repeats}</span>
          <button
            type="button"
            className="icon plain"
            aria-label="반복 늘리기"
            disabled={repeats >= 10}
            onClick={() => setRepeats(repeats + 1)}
          >
            <Plus />
          </button>
        </div>
      </div>
    </div>
  )
}

export function ModelPicker({ close }: { close: () => void }) {
  const { s, models, setModels } = useLab()
  const [draft, setDraft] = useState(models)
  return (
    <Modal
      title="비교할 모델"
      close={close}
      footer={
        <>
          <span>{draft.length}개 선택</span>
          <button
            type="button"
            className="primary"
            disabled={!draft.length}
            onClick={() => {
              setModels(draft)
              close()
            }}
          >
            선택 적용
          </button>
        </>
      }
    >
      <div className="stack tight">
        {s.models.map((m) => (
          <button
            type="button"
            key={m}
            className="choice"
            aria-pressed={draft.includes(m)}
            onClick={() => setDraft(toggle(draft, m))}
          >
            <Boxes />
            {modelName(m)}
            <Tick checked={draft.includes(m)} />
          </button>
        ))}
      </div>
    </Modal>
  )
}
