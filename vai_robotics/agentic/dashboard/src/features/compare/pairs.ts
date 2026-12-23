import type { Configuration, Trial } from '../../types'

type Experiment = Trial & { configuration: Configuration }
export type Outcome = 'base' | 'variant' | 'both' | 'neither' | 'unrated'
export type Pair = { base: Experiment; variant: Experiment; outcome: Outcome }

function outcome(base: Trial, variant: Trial): Outcome {
  const a = base.benchmark_success,
    b = variant.benchmark_success
  if (a == null || b == null) return 'unrated'
  if (a && b) return 'both'
  if (a) return 'base'
  return b ? 'variant' : 'neither'
}

// Comparisons must use one run of each condition from the same replicate. Missing or
// ambiguous counterparts cannot contribute evidence for either condition.
export function pairGroups(rows: Trial[]) {
  const cases = new Map<string, Map<string, Experiment | null>>()
  for (const r of rows) {
    const c = r.configuration
    if (r.mode !== 'sim' || !c || !r.task || r.seed == null || !r.repeat || !r.group || !r.task_revision)
      continue
    const key = JSON.stringify([
      r.group,
      !!r.example,
      r.model,
      r.scene,
      r.controller,
      r.task_revision,
      r.task,
      r.seed,
      r.repeat,
      r.instruction,
      r.variant,
      r.preset,
      c.revision,
      c.source_revision,
      r.limits?.steps,
      r.limits?.turns,
      r.inputs,
      r.camera_views,
      r.history_mode,
    ])
    const conditions = cases.get(key) ?? new Map<string, Experiment | null>()
    const id = Object.keys(c.changes).length ? c.id : 'base'
    conditions.set(id, conditions.has(id) ? null : { ...r, configuration: c })
    cases.set(key, conditions)
  }

  const groups = new Map<string, Pair[]>()
  for (const conditions of cases.values()) {
    const base = conditions.get('base')
    if (!base) continue
    for (const [id, variant] of conditions) {
      if (id === 'base' || !variant) continue
      const key = JSON.stringify([base.group, base.model, base.configuration.id, id])
      const pairs = groups.get(key) ?? []
      pairs.push({ base, variant, outcome: outcome(base, variant) })
      groups.set(key, pairs)
    }
  }
  return groups
}
