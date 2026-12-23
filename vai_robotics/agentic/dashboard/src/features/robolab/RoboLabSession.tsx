import { type ReactNode, useState } from 'react'
import { Modal, useLab } from '../../shared'
import type { InstructionVariant } from '../../types'
import { episodeOptions } from './robolab.styles'
import { TaskSelector } from './TaskSelector'
import { useTaskCatalog } from './useTaskCatalog'

const maxSeed = 2147483647

export function RoboLabSession({ close, children }: { close: () => void; children: ReactNode }) {
  const { s, post, posting, offline, error, go } = useLab()
  const { catalog, issue } = useTaskCatalog()
  const [task, select] = useState(s.task ?? 'BananaInBowlTask')
  const [variant, setVariant] = useState<InstructionVariant>(s.variant ?? 'default')
  const [seed, setSeed] = useState(String(s.seed ?? 0))
  const [joints, setJoints] = useState(s.scene !== 'robolab' || s.inputs.includes('joints'))

  const validSeed = /^\d+$/.test(seed) && Number(seed) <= maxSeed
  const selected = catalog?.tasks.find((t) => t.id === task)
  const blocked = posting || offline || s.busy || !catalog?.available || !selected || !validSeed
  async function start() {
    if (blocked) return
    const state = await post('session', {
      mode: 'sim',
      scene: 'robolab',
      task,
      seed: Number(seed),
      variant: selected.instruction[variant] ? variant : 'default',
      inputs: joints ? ['image', 'joints'] : ['image'],
    })
    if (state) {
      if (window.location.hash !== '#batch') go('lab')
      close()
    }
  }
  return (
    <Modal
      title="새 세션"
      size="medium"
      close={close}
      footer={
        <>
          <span className="muted">정책과 모델은 세션 시작 후 선택합니다.</span>
          <button type="button" className="primary" onClick={start} disabled={blocked}>
            세션 시작
          </button>
        </>
      }
    >
      <div className="stack">
        {children}
        {issue && (
          <p className="red" role="alert">
            {issue}
          </p>
        )}
        {!catalog && !issue && <p role="status">RoboLab 과제 불러오는 중…</p>}
        {catalog && !catalog.available && (
          <p className="warning" role="alert">
            {catalog.reason || '이 서버에서는 RoboLab을 실행할 수 없습니다.'}
          </p>
        )}
        {catalog?.available && (
          <>
            <TaskSelector
              tasks={catalog.tasks}
              task={task}
              select={select}
              variant={variant}
              setVariant={setVariant}
            />
            <div css={episodeOptions}>
              <label>
                초기 시드
                <input
                  type="number"
                  inputMode="numeric"
                  min={0}
                  max={maxSeed}
                  step={1}
                  value={seed}
                  aria-invalid={!validSeed}
                  onChange={(e) => setSeed(e.target.value)}
                />
              </label>
              <div>
                <b>모델 입력</b>
                <div className="inline">
                  <span>카메라 3대</span>
                  <label className="inline">
                    <input
                      type="checkbox"
                      checked={joints}
                      onChange={(e) => setJoints(e.target.checked)}
                    />
                    관절 정보
                  </label>
                </div>
              </div>
            </div>
            <small className="muted">
              관절 선택은 직접 설정에 적용됩니다. 연구 정책은 각 논문의 관측 항목을 따릅니다.
            </small>
            {!validSeed && (
              <p className="red" role="alert">
                시드는 0부터 {maxSeed.toLocaleString('ko-KR')}까지의 정수로 입력하세요.
              </p>
            )}
          </>
        )}
        {error && <p className="red">{error}</p>}
      </div>
    </Modal>
  )
}
