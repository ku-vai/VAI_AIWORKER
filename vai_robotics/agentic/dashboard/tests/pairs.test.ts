import assert from 'node:assert/strict'
import { test } from 'node:test'
import { pairGroups } from '../src/features/compare/pairs.ts'
import type { Trial } from '../src/types'

function row(seed: number, success: boolean | null, condition = 'base', repeat = 1): Trial {
  return {
    id: [seed, condition, repeat].join('-'),
    scene: 'tabletop',
    mode: 'sim',
    group: 'g1',
    task: 'matching',
    task_revision: 'v2',
    instruction: 'put in matching bowls',
    seed,
    model: 'gpt-6.3-astra',
    repeat,
    preset: 'inner-monologue',
    benchmark_success: success,
    configuration: {
      id: condition,
      revision: 3,
      changes: condition === 'base' ? {} : { feedback: condition },
    },
  } as Trial
}

test('contrasts on matching seed and replicate, preserving false and missing assessments', () => {
  const rows = [
    row(0, false),
    row(1, true),
    row(2, true),
    row(3, false),
    row(4, true),
    row(4, false, 'base', 2),
    row(4, true, 'success', 2),
    row(0, true, 'success'),
    row(1, false, 'success'),
    row(2, true, 'success'),
    row(3, false, 'success'),
    row(4, null, 'success'),
  ]
  const groups = pairGroups(rows)
  assert.equal(groups.size, 1)
  const pairs = [...groups.values()][0]
  assert.deepEqual(
    pairs.map((p) => p.outcome),
    ['variant', 'base', 'both', 'neither', 'unrated', 'variant'],
  )
  for (const p of pairs) {
    assert.equal(p.base.seed, p.variant.seed)
    assert.equal(p.base.repeat, p.variant.repeat)
  }
})

test('ambiguous rows, real data and unmatched conditions are excluded', () => {
  const base = row(0, true),
    variant = row(0, true, 'objects')
  assert.ok(variant.configuration)
  for (const change of [
    { group: 'g2' },
    { example: true },
    { seed: 1 },
    { task: 'pick-place' },
    { repeat: 2 },
    { task_revision: 'v3' },
    { instruction: 'new goal' },
    { model: 'other' },
    { mode: 'real' as const },
    { preset: 'saycan' },
    { configuration: { ...variant.configuration, revision: 4 } },
  ])
    assert.equal(pairGroups([base, { ...variant, ...change }]).size, 0)
  assert.equal(pairGroups([base, base, variant]).size, 0)
  assert.equal(pairGroups([base, variant, variant]).size, 0)
  assert.equal(pairGroups([variant]).size, 0)
})

test('the Table 1 sweep yields two independent sets of 400 comparisons', () => {
  const rows: Trial[] = []
  for (let t = 0; t < 8; t++)
    for (let seed = 0; seed < 50; seed++)
      for (const name of ['objects', 'base', 'success'])
        rows.push({ ...row(seed, true, name), task: `task-${t}` })
  const groups = pairGroups(rows)
  assert.deepEqual(
    [...groups.values()].map((g) => g.length),
    [400, 400],
  )
  for (const pairs of groups.values())
    for (const pair of pairs) assert.equal(pair.base.task, pair.variant.task)
})
