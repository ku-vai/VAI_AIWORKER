import { css } from '@emotion/react'
import { useLab } from '../../shared'

const fields = css({
  display: 'grid',
  gridTemplateColumns: 'repeat(2, minmax(0, 1fr))',
  gap: '6px 12px',
  '& label': { fontSize: 13, margin: 0, gap: 6 },
  '& input': { width: '100%', minWidth: 0 },
  '& small': { gridColumn: '1 / -1', color: 'var(--gray)', lineHeight: 1.5 },
})

export function useRealBudget() {
  const { s, catalog, presets, budgets, setBudgets } = useLab()
  const max = catalog.real_budget_max
  const limits = presets.amp1?.limits ?? s.limits
  const turns = budgets.realTurns ?? String(limits.turns)
  const steps = budgets.realSteps ?? String(limits.steps)
  const valid = (v: string) => /^\d+$/.test(v) && +v >= 1 && +v <= max
  const change = (field: 'realTurns' | 'realSteps', value: string) =>
    setBudgets((old) => ({ ...old, [field]: value }))
  return { max, turns, steps, valid, invalid: !valid(turns) || !valid(steps), change }
}

export function RealBudget({ value }: { value: ReturnType<typeof useRealBudget> }) {
  const { max, turns, steps, valid, change } = value
  return (
    <div css={fields}>
      <label>
        모델 호출 한도
        <input
          type="number"
          id="real-turns"
          inputMode="numeric"
          min={1}
          max={max}
          step={1}
          value={turns}
          aria-invalid={!valid(turns)}
          onChange={(e) => change('realTurns', e.target.value)}
        />
      </label>
      <label>
        전체 동작 한도
        <input
          type="number"
          id="real-steps"
          inputMode="numeric"
          min={1}
          max={max}
          step={1}
          value={steps}
          aria-invalid={!valid(steps)}
          onChange={(e) => change('realSteps', e.target.value)}
        />
      </label>
      <small>실행당 각각 1~{max} · 호출이 많아질수록 사용량과 시간이 늘어납니다.</small>
    </div>
  )
}
