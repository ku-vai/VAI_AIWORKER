import { type ReactNode, useEffect, useState } from 'react'
import { api, Modal, Tick, toggle, useLab } from '../../shared'

type Task = { task: string; task_title: string; task_instruction: string; seed: number }

function useTasks(seed: string) {
  const [tasks, setTasks] = useState<Task[]>([])
  const [message, setMessage] = useState('')
  const valid = /^\d+$/.test(seed) && +seed <= 2147483647
  useEffect(() => {
    if (!valid) return
    let current = true
    setMessage('')
    api<Task[]>(`tabletop?seed=${seed}`)
      .then((t) => {
        if (current) setTasks(t)
      })
      .catch((e) => {
        if (current) setMessage(String(e))
      })
    return () => {
      current = false
    }
  }, [seed, valid])
  return {
    tasks: valid && tasks[0]?.seed === +seed ? tasks : [],
    message: valid ? message : '0부터 2147483647 사이 정수를 입력하세요.',
  }
}

export function TabletopSession({ children, close }: { children: ReactNode; close: () => void }) {
  const { s, post, posting, offline, go, error, policy, catalog } = useLab()
  const current = s.scene === 'tabletop'
  const [seed, setSeed] = useState(
    String(
      current ? s.seed : (catalog.tabletop_presets.find((p) => p.id === 'saycan')?.reference_seed ?? 0),
    ),
  )
  const [id, setId] = useState(current ? s.task : 'saycan-demo')
  const { tasks, message } = useTasks(seed)
  const task = tasks.find((t) => t.task === id)
  const preset = catalog.tabletop_presets.find((p) => p.id === policy)?.id ?? 'saycan'
  async function start() {
    if (!task) return
    if (
      await post('session', { mode: 'sim', scene: 'tabletop', task: task.task, seed: task.seed, preset })
    ) {
      if (window.location.hash !== '#batch') go('lab')
      close()
    }
  }
  return (
    <Modal
      title="새 세션"
      close={close}
      footer={
        <>
          <span className="muted">UR5e · 평행 그리퍼 · PyBullet</span>
          <button
            type="button"
            className="primary"
            disabled={!task || offline || posting || s.busy}
            onClick={start}
          >
            세션 시작
          </button>
        </>
      }
    >
      <div className="stack">
        {children}
        <label>
          Tabletop 과제
          <select value={id ?? ''} disabled={!tasks.length} onChange={(e) => setId(e.target.value)}>
            {tasks.map((t) => (
              <option key={t.task} value={t.task}>
                {t.task_title}
              </option>
            ))}
          </select>
        </label>
        <label>
          배치 시드
          <input
            type="number"
            value={seed}
            min={0}
            max={2147483647}
            onChange={(e) => setSeed(e.target.value)}
          />
        </label>
        {task && (
          <div className="box">
            <b>과제 지시</b>
            <p>{task.task_instruction}</p>
          </div>
        )}
        <p className="muted">
          같은 과제와 시드는 매번 같은 물체 배치에서 시작합니다. 세션을 연 뒤 정책과 모델을 자유롭게 바꿀
          수 있습니다.
        </p>
        {(message || error) && <p className="red">{message || error}</p>}
      </div>
    </Modal>
  )
}

export function TabletopTasks({ close }: { close: () => void }) {
  const { s, extraTasks, setExtraTasks } = useLab()
  const [draft, setDraft] = useState(extraTasks)
  const { tasks, message } = useTasks(String(s.seed))
  return (
    <Modal
      title="비교할 Tabletop 과제"
      close={close}
      size="medium"
      footer={
        <>
          <button type="button" className="link" onClick={() => setDraft([])}>
            추가 선택 지우기
          </button>
          <button
            type="button"
            className="primary"
            onClick={() => {
              setExtraTasks(draft)
              close()
            }}
          >
            {draft.length + 1}개 적용
          </button>
        </>
      }
    >
      <div className="stack tight">
        {message && <p className="red">{message}</p>}
        {tasks.map((t) => {
          const active = t.task === s.task
          const checked = active || draft.includes(t.task)
          return (
            <button
              type="button"
              key={t.task}
              className="choice"
              aria-pressed={checked}
              disabled={active}
              onClick={() => setDraft(toggle(draft, t.task))}
            >
              <div>
                {t.task_title}
                {active ? ' · 현재 과제' : ''}
                <small>{t.task_instruction}</small>
              </div>
              <Tick checked={checked} />
            </button>
          )
        })}
      </div>
    </Modal>
  )
}
