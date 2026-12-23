import { videoAvailable } from '../../shared'
import type { Trial } from '../../types'

export function groupTrials(rows: Trial[], key: (row: Trial) => string) {
  const groups = new Map<string, Trial[]>()
  for (const row of rows) {
    const id = key(row)
    const group = groups.get(id)
    if (group) group.push(row)
    else groups.set(id, [row])
  }
  return groups
}

export function summarize(group: Trial[]) {
  const done = group.filter((v) => v.status === 'completed')
  const measured = done.filter((r) => videoAvailable(r))
  const assessed = group.filter((r) => r.task && r.benchmark_success != null)
  const successes = assessed.filter((r) => r.benchmark_success).length
  const rated = group.filter((v) => v.rating)
  const average = (value: (r: Trial) => number) =>
    measured.reduce((sum, r) => sum + value(r), 0) / measured.length
  return {
    r: group[0],
    completed: `${done.length} / ${group.length}`,
    official: assessed.length
      ? `${successes} / ${assessed.length} (${((100 * successes) / assessed.length).toFixed(1)}%)`
      : '미평가',
    metric: rated.length
      ? `${rated.filter((v) => v.rating === 'success').length} / ${rated.length}`
      : '미평가',
    encoding: done.some((r) => r.video_status === 'encoding'),
    means: measured.length
      ? {
          calls: average((v) => v.turns.length),
          motion: average((v) => v.motion_s),
          wait: average((v) => v.model_s),
          skill: average((v) => v.skill_s ?? 0),
          full: average((v) => v.full_s),
        }
      : null,
  }
}

export interface ComparisonProps {
  rows: Trial[]
  varied: boolean
}
