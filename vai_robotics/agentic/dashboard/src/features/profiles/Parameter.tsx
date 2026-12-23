import { useId } from 'react'
import type { Control, Value } from '../../types'
import { display } from './values'

type Props = { field: Control; value: Value; change: (value: Value) => void }
export function Parameter({ field: f, value, change }: Props) {
  const id = useId()
  const label = (
    <span className={value === f.default ? '' : 'changed'}>
      {f.label}
      <small>
        기준 {display(f, f.default)}
        {f.kind === 'number' && ` · ${f.min}~${f.max}`}
      </small>
    </span>
  )
  if (f.kind === 'text')
    return (
      <label>
        {f.label}
        <textarea
          value={String(value)}
          rows={3}
          maxLength={f.max}
          placeholder="기준 실험에서는 비워 둡니다."
          onChange={(e) => change(e.target.value)}
        />
      </label>
    )
  return (
    <label htmlFor={id} className="parameter">
      {label}
      {f.kind === 'select' ? (
        <select id={id} value={String(value)} onChange={(e) => change(e.target.value)}>
          {Object.entries(f.choices).map(([key, label]) => (
            <option key={key} value={key}>
              {label}
            </option>
          ))}
        </select>
      ) : f.kind === 'boolean' ? (
        <input
          id={id}
          type="checkbox"
          checked={Boolean(value)}
          onChange={(e) => change(e.target.checked)}
        />
      ) : (
        <input
          id={id}
          type="number"
          min={f.min}
          max={f.max}
          step={f.step}
          value={Number.isNaN(value) ? '' : String(value)}
          onChange={(e) => change(e.target.valueAsNumber)}
        />
      )}
    </label>
  )
}
