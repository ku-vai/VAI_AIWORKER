import { useState } from 'react'
import { api, useLab } from '../../shared'
import { brief } from '../profiles/profile.styles'
import { Plans } from '../tabletop/Plans'

type Family = { task: string; inner_monologue: boolean }
const preset = 'inner-monologue'

export function SeedSweep() {
  const {
    s,
    model,
    models,
    post,
    setModels,
    setPolicy,
    setSetups,
    setExtraTasks,
    setVariants,
    seedCount,
    setSeedCount,
    setRepeats,
    setError,
  } = useLab()
  const [loading, setLoading] = useState(false)
  const start = s.seed ?? 0
  async function loadTable() {
    setLoading(true)
    try {
      const tasks = (await api<Family[]>('tabletop?seed=0')).filter((t) => t.inner_monologue)
      const [first, ...rest] = tasks
      if (tasks.length !== 8) throw new Error('논문 표 1의 과제 목록을 확인할 수 없습니다.')
      if (
        !(await post('session', { mode: 'sim', scene: 'tabletop', task: first.task, preset, seed: 0 }))
      )
        return
      setPolicy(preset)
      setModels([models[0] || model])
      setSetups([preset])
      setExtraTasks(rest.map((t) => t.task))
      setVariants(['objects', 'success'].map((feedback) => ({ preset, settings: { feedback } })))
      setSeedCount(50)
      setRepeats(1)
    } catch (error) {
      setError(String(error))
    } finally {
      setLoading(false)
    }
  }
  return (
    <div css={brief}>
      <div className="row">
        <label htmlFor="seed-count">
          <b>서로 다른 초기 배치 수</b>
          <small>
            {seedCount > 1 ? `시드 ${start}~${start + seedCount - 1}` : `시드 ${start}`} · 모든 조건에
            동일 적용
          </small>
        </label>
        <input
          type="number"
          style={{ width: '5em' }}
          min={1}
          max={50}
          id="seed-count"
          value={seedCount || ''}
          onChange={(e) => setSeedCount(Number(e.target.value))}
        />
      </div>
      {seedCount > 1 && (
        <small>
          기본 지시는 배치마다 물체와 목표에 맞춰 바뀝니다. 직접 입력한 지시는 그대로 유지합니다.
        </small>
      )}
      <details>
        <summary>Inner Monologue · 논문 표 1</summary>
        <p>
          새 SIM 세션에 물체 목록, 직전 성공 여부, 달성한 하위 목표의 세 조건을 불러옵니다. 첫 번째
          모델로 과제 8개 × 3조건 × 50개 배치, 총 1,200회입니다.
        </p>
        <p>
          모델 사용량과 저장 공간이 많이 필요합니다. 배치 수를 줄여 시험할 수 있습니다. 불러온 뒤 비교
          실행을 눌러야 시작합니다.
        </p>
        <button type="button" className="link accent" onClick={loadTable} disabled={loading}>
          표 1 · LLM 3조건 불러오기
        </button>
      </details>
      <Plans />
    </div>
  )
}
