import { CopyPlus, X } from 'lucide-react'
import { useState } from 'react'
import { useLab } from '../../shared'
import type { Preset, Settings } from '../../types'
import { Editor } from './Editor'
import { brief } from './profile.styles'
import { summary } from './values'

type Edit = { p: Preset; value: Settings; index: number }
export function Variants() {
  const { catalog, setups, variants, setVariants, presets } = useLab()
  const [editing, edit] = useState<Edit | null>(null)
  const policies = catalog.presets.filter((p) => p.controls && setups.includes(p.id))
  if (!policies.length && !variants.length) return null
  return (
    <div css={brief}>
      <b>같은 정책에서 조건 바꾸기</b>
      <small>선택한 기준은 그대로 두고, 바꾼 조건을 별도 실험으로 추가합니다.</small>
      <div className="actions">
        {policies.map((p) => (
          <button
            key={p.id}
            type="button"
            className="link accent"
            onClick={() => edit({ p, value: {}, index: -1 })}
          >
            <CopyPlus />
            {p.label}
          </button>
        ))}
      </div>
      {variants.map((v, index) => {
        const p = presets[v.preset]
        return (
          <div key={v.preset + JSON.stringify(v.settings)} className="box">
            <div className="row">
              <b>
                {p.label} · 변경 {index + 1}
              </b>
              <div className="inline">
                <button
                  type="button"
                  className="link"
                  onClick={() => edit({ p, value: v.settings, index: -1 })}
                >
                  복제 후 수정
                </button>
                <button
                  type="button"
                  className="link"
                  onClick={() => edit({ p, value: v.settings, index })}
                >
                  수정
                </button>
                <button
                  type="button"
                  className="icon plain"
                  aria-label={`${p.label} 변경 조건 제거`}
                  onClick={() => setVariants((old) => old.filter((_, i) => i !== index))}
                >
                  <X />
                </button>
              </div>
            </div>
            <small>{summary(p, v.settings)}</small>
          </div>
        )
      })}
      {editing && (
        <Editor
          p={editing.p}
          value={editing.value}
          batchIndex={editing.index}
          close={() => edit(null)}
        />
      )}
    </div>
  )
}
