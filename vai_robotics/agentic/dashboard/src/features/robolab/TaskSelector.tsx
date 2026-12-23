import { Check } from 'lucide-react'
import { useEffect, useRef } from 'react'
import { taskName, variantLabels } from '../../shared'
import type { InstructionVariant } from '../../types'
import { taskPicker } from './robolab.styles'
import { type Task, useTaskSearch } from './useTaskSearch'

interface Props {
  tasks: Task[]
  task: string
  select: (id: string) => void
  variant: InstructionVariant
  setVariant: (id: InstructionVariant) => void
}

const variants: InstructionVariant[] = ['default', 'vague', 'specific']

export function TaskSelector({ tasks, task, select, variant, setVariant }: Props) {
  const { results, filters, reset } = useTaskSearch(tasks)
  const index = Math.max(
    0,
    results.findIndex((t) => t.id === task),
  )
  const selected = results[index]
  const list = useRef<HTMLDivElement>(null)
  const selectedId = selected?.id
  useEffect(() => {
    select(selectedId ?? '')
    const container = list.current
    const row = container?.children[index]
    if (!container || !(row instanceof HTMLElement)) return
    const reveal = () => {
      const { offsetTop: top, offsetHeight: height } = row
      if (container.scrollTop > top) container.scrollTop = top
      if (container.scrollTop + container.clientHeight < top + height)
        container.scrollTop = top + height - container.clientHeight
    }
    const resize = new ResizeObserver(reveal)
    resize.observe(container)
    return () => resize.disconnect()
  }, [index, selectedId, select])
  const active = selected?.instruction[variant] ? variant : 'default'
  return (
    <div css={taskPicker}>
      <div className="row">
        <b>
          RoboLab 과제{' '}
          <em>
            {results.length} / {tasks.length}
          </em>
        </b>
        <small>DROID · 7축 + 그리퍼</small>
      </div>
      {filters}
      {selected ? (
        <div className="picker">
          <div className="tasks" ref={list} role="radiogroup" aria-label="과제 목록">
            {results.map((t) => (
              <label key={t.id} title={t.id}>
                <input
                  type="radio"
                  name="robolab-task"
                  aria-label={t.id}
                  checked={t.id === selected.id}
                  onChange={() => select(t.id)}
                />
                {taskName(t.id)}
                {t.id === selected.id && <Check />}
              </label>
            ))}
          </div>
          <div className="preview">
            <b>{selected.id}</b>
            <div className="tags">
              {selected.tags.map((t) => (
                <span key={t}>{t}</span>
              ))}
            </div>
            <fieldset className="tabs" aria-label="지시 유형">
              {variants
                .filter((v) => selected.instruction[v])
                .map((v) => (
                  <button
                    type="button"
                    title={v}
                    aria-pressed={active === v}
                    key={v}
                    onClick={() => setVariant(v)}
                  >
                    {v === 'vague' ? '모호' : variantLabels[v]}
                  </button>
                ))}
            </fieldset>
            <p aria-live="polite">{selected.instruction[active]}</p>
          </div>
        </div>
      ) : (
        <div className="empty">
          조건에 맞는 과제가 없습니다.{' '}
          <button type="button" className="link accent" onClick={reset}>
            필터 초기화
          </button>
        </div>
      )}
    </div>
  )
}
