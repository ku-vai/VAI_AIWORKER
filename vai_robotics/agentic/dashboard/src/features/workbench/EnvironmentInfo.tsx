import { ListPlus, X } from 'lucide-react'
import { useState } from 'react'
import { environment, taskDetails, taskName, toggle, useLab } from '../../shared'
import { BatchTasks } from '../robolab'
import { TabletopTasks } from '../tabletop/TabletopSession'
import { environmentInfo } from './instruction.styles'

export function EnvironmentInfo({ batch }: { batch: boolean }) {
  const { s, instruction, setDialog, extraTasks, setExtraTasks } = useLab()
  const [picking, setPicking] = useState(false)
  const benchmark = Boolean(s.task)
  return (
    <div css={environmentInfo}>
      <div className="row">
        <div className="inline">
          <span className="muted">실행 환경</span>
          <b>{environment(s)}</b>
        </div>
        <button type="button" className="link accent" onClick={() => setDialog('session')}>
          변경
        </button>
      </div>
      {benchmark && (
        <div className="row">
          <div title={s.task ?? undefined}>
            <b>{s.task_title || taskName(s.task)}</b>
            <small>{taskDetails({ ...s, instruction })}</small>
          </div>
          {batch && (
            <button type="button" className="link accent" onClick={() => setPicking(true)}>
              <ListPlus />
              {extraTasks.length ? '과제 편집' : '과제 추가'}
            </button>
          )}
        </div>
      )}
      {benchmark && batch && extraTasks.length > 0 && (
        <>
          <div className="inline task-chips">
            {extraTasks.map((id) => (
              <button
                type="button"
                key={id}
                aria-label={`${taskName(id)} 제외`}
                onClick={() => setExtraTasks(toggle(extraTasks, id))}
              >
                {taskName(id)}
                <X />
              </button>
            ))}
          </div>
          <small>
            아래 지시는 {taskName(s.task)}에만 적용합니다. 추가 과제는 각 과제의 원래 지시와 같은 시드를
            사용합니다.
          </small>
        </>
      )}
      {picking &&
        (s.scene === 'tabletop' ? (
          <TabletopTasks close={() => setPicking(false)} />
        ) : (
          <BatchTasks close={() => setPicking(false)} />
        ))}
    </div>
  )
}
