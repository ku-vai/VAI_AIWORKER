import { Download, FolderOpen, Upload } from 'lucide-react'
import { useRef, useState } from 'react'
import { api, useLab } from '../../shared'
import type { Variant } from '../../types'
import { ordered } from '../profiles/values'

interface TablePlan {
  format: 'agentic.tabletop/1'
  seed: number
  seed_count: number
  repeats: number
  tasks: string[]
  models: string[]
  instruction: string
  variants: Variant[]
  agentic_turns?: number | null
  total: number
}

function download(data: TablePlan) {
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }),
  )
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = `agentic-${data.tasks[0]}-${data.total}.json`
  anchor.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function Plans({ group }: { group?: string }) {
  const lab = useLab()
  const { s, models, variants, setups, seedCount, repeats, instruction, budgets, extraTasks } = lab
  const [pending, setPending] = useState(false)
  const input = useRef<HTMLInputElement>(null)
  const disabled = lab.offline || pending || s.busy || lab.posting

  function current() {
    const conditions = ordered(setups, variants, lab.savedOrder)
    return {
      format: 'agentic.tabletop/1',
      task_revision: s.task_revision,
      seed: s.seed,
      seed_count: seedCount,
      repeats,
      tasks: [s.task, ...extraTasks],
      models,
      instruction,
      variants: conditions,
      agentic_turns:
        conditions.some((v) => v.preset === 'agentic') && budgets.tabletop != null
          ? Number(budgets.tabletop)
          : null,
    }
  }
  async function apply(plan: TablePlan) {
    const first = plan.variants[0]
    const state = await lab.post('session', {
      mode: 'sim',
      scene: 'tabletop',
      task: plan.tasks[0],
      seed: plan.seed,
      preset: first.preset,
    })
    if (!state) return
    lab.setSavedOrder(plan.variants)
    lab.setPolicy(first.preset)
    lab.setModel(plan.models[0])
    lab.setDrafts((prev) => ({ ...prev, [first.preset]: first.settings }))
    lab.setModels(plan.models)
    lab.setInstruction(plan.instruction)
    lab.setRepeats(plan.repeats)
    lab.setSeedCount(plan.seed_count)
    lab.setExtraTasks(plan.tasks.slice(1))
    lab.setSetups(plan.variants.filter((v) => !Object.keys(v.settings).length).map((v) => v.preset))
    lab.setVariants(plan.variants.filter((v) => Object.keys(v.settings).length))
    lab.setBudgets((prev) => {
      const next = { ...prev }
      if (plan.agentic_turns != null) next.tabletop = String(plan.agentic_turns)
      else delete next.tabletop
      return next
    })
    lab.go('batch')
  }

  async function transfer(mode: 'open' | 'save', file?: File) {
    if (disabled) return
    setPending(true)
    lab.setError('')
    try {
      if (file && file.size > 500000)
        throw new Error('비교 설정은 500 KB 이하 JSON 파일만 읽을 수 있습니다.')
      const data = file ? JSON.parse(await file.text()) : group ? { group } : current()
      if (file && data?.format !== 'agentic.tabletop/1')
        throw new Error('Agentic Tabletop 비교 설정 파일을 선택하세요.')
      const plan = await api<TablePlan>('tabletop/plan', data)
      if (mode === 'save') download(plan)
      else await apply(plan)
    } catch (error) {
      lab.setError(error instanceof Error ? error.message : String(error))
    } finally {
      setPending(false)
    }
  }
  return (
    <div className="inline">
      <button type="button" className="link accent" disabled={disabled} onClick={() => transfer('save')}>
        <Download /> 비교 설정 저장
      </button>
      {group ? (
        <button
          type="button"
          className="link accent"
          disabled={disabled}
          onClick={() => transfer('open')}
        >
          <FolderOpen /> 같은 설정으로 비교 열기
        </button>
      ) : (
        <>
          <input
            hidden
            ref={input}
            type="file"
            accept=".json,application/json"
            aria-label="Tabletop 비교 설정 파일"
            onChange={(e) => {
              const f = e.target.files?.[0]
              e.target.value = ''
              if (f) void transfer('open', f)
            }}
          />
          <button
            type="button"
            className="link accent"
            onClick={() => input.current?.click()}
            disabled={disabled}
          >
            <Upload /> 파일 불러오기
          </button>
        </>
      )}
    </div>
  )
}
