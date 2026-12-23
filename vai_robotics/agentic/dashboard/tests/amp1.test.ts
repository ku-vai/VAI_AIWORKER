import assert from 'node:assert/strict'
import { test } from 'node:test'
import { ampConditions, selectedWrists } from '../src/shared/amp1.ts'
import { setupName, title } from '../src/shared/format.ts'
import type { Preset } from '../src/types'

const wrists = ['wrist_left', 'wrist_right']
const choices = [
  ['amp1-rgb', 'RGB'],
  ['amp1-calibrated', 'RGB+C'],
  ['amp1-rgbd', 'RGB+C+D'],
  ['amp1', 'RGB+C+D+T'],
].map(
  ([id, condition]) =>
    ({
      id,
      condition,
      policy: 'amp1',
      depth: condition.includes('+D'),
      wrist_cameras: wrists,
    }) as Preset,
)

test('single and comparison selectors expose the four cumulative conditions in order', () => {
  const items = [{ id: 'direct', policy: 'direct' } as Preset, ...choices.toReversed()]
  assert.deepEqual(ampConditions(items), choices)
  assert.equal(items[1].id, 'amp1')
  for (const p of choices) assert.equal(title(p), `AMP1 · ${p.condition}`)
})

test('default to the primary video for depth, and keep explicit camera choices', () => {
  for (const [i, p] of choices.entries()) {
    assert.deepEqual(selectedWrists(p), i < 2 ? wrists : [])
    assert.deepEqual(selectedWrists(p, ['wrist_left']), ['wrist_left'])
    assert.deepEqual(selectedWrists(p, []), [])
  }
})

test('old local records retain the actual observation condition', () => {
  const row = { preset: 'amp1', mode: 'sim' as const, scene: 'shirt' as const }
  assert.equal(setupName({ ...row, amp1_condition: 'RGB+C+D' }, {}), 'AMP1 · RGB+C+D')
  assert.equal(
    setupName({ ...row, scene: 'robolab', amp1_condition: 'RGB+C+D+T' }, {}),
    'DROID · AMP1 · RGB+C+D+T',
  )
})

test('recorded SG2 cameras and kernel distinguish otherwise identical trials', () => {
  const row = {
    preset: 'amp1',
    mode: 'real' as const,
    scene: 'arm' as const,
    amp1_condition: 'RGB+C+D+T',
    camera_views: ['head'],
  }
  const local_kernel = { sha256: 'abcdef1234567890', sensor_requests_per_cell: null }
  assert.equal(setupName(row, {}), 'AMP1 · RGB+C+D+T · 헤드')
  assert.equal(setupName({ ...row, local_kernel }, {}), 'AMP1 · RGB+C+D+T · 헤드 · 커널 abcdef12')
  assert.match(
    setupName({ ...row, camera_views: ['head', ...wrists] }, {}),
    /헤드 \+ 왼쪽 손목 \+ 오른쪽 손목/,
  )
})
