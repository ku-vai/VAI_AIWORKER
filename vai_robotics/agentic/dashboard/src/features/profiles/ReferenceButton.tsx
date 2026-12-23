import { useLab } from '../../shared'
import type { Preset } from '../../types'
export function ReferenceButton({ p }: { p: Preset }) {
  const { s, posting, post, setPolicy, setDrafts, go } = useLab()
  if (!p.reference_task) return null
  async function open() {
    const state = await post('session', {
      mode: 'sim',
      scene: 'tabletop',
      task: p.reference_task,
      seed: p.reference_seed ?? 0,
      preset: p.id,
    })
    if (!state) return
    setPolicy(p.id)
    setDrafts((old) => ({ ...old, [p.id]: {} }))
    go('lab')
  }
  return (
    <button type="button" className="link accent" disabled={s.busy || posting} onClick={open}>
      Tabletop 기준 과제 열기
    </button>
  )
}
