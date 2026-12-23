import { useLab } from '../../shared'
import type { State } from '../../types'
import { EnvironmentInfo } from './EnvironmentInfo'
import { command } from './instruction.styles'

const examples: Record<State['scene'], [string, string][]> = {
  robolab: [],
  tabletop: [],
  shirt: [
    ['티셔츠 접기', '양팔로 티셔츠를 반듯하게 접어 줘.'],
    ['뒤집기', '티셔츠를 뒤집어 줘.'],
    ['소매 정리', '티셔츠의 양쪽 소매만 안으로 접어 줘.'],
  ],
  arm: [
    ['양손 올리기', '양손을 동시에 6cm 올렸다가 원래 자세로 돌아와.'],
    ['그리퍼 닫기', '오른손 그리퍼를 40% 닫아 줘.'],
  ],
}

export function Instruction({ batch, edit }: { batch: boolean; edit: () => void }) {
  const { s, instruction, setInstruction } = useLab()
  const { scene } = s
  const choices = s.task_instruction ? [['과제 지시 복원', s.task_instruction]] : examples[scene]
  return (
    <section css={command} className="panel command">
      <EnvironmentInfo key={s.session} batch={batch} />
      <div className="row">
        <label htmlFor="instruction">작업 지시</label>
        <div className="inline chips">
          {choices.map(([name, value]) => (
            <button
              type="button"
              key={name}
              disabled={s.busy}
              onClick={() => {
                edit()
                setInstruction(value)
              }}
            >
              {name}
            </button>
          ))}
        </div>
      </div>
      <textarea
        id="instruction"
        rows={2}
        value={instruction}
        onFocus={edit}
        onChange={(e) => setInstruction(e.target.value)}
        disabled={s.busy}
        maxLength={2000}
        onKeyDown={(e) => {
          if (s.mode !== 'real' && e.key === 'Enter' && (e.ctrlKey || e.metaKey))
            document.getElementById('run')?.click()
        }}
        placeholder={
          scene === 'shirt'
            ? '예) 양팔로 티셔츠를 반듯하게 접어 줘.'
            : '로봇에게 수행할 작업을 입력하세요.'
        }
      />
      {scene === 'robolab' && s.task_instruction && s.task_instruction.trim() !== instruction.trim() && (
        <small>
          지시를 바꿔도 RoboLab의 자동 판정 조건은 같습니다. 원래 과제는 “{s.task_instruction}”입니다.
        </small>
      )}
      {scene === 'tabletop' && s.task_instruction?.trim() !== instruction.trim() && (
        <small>직접 입력한 지시는 원래 과제의 자동 판정에서 제외합니다.</small>
      )}
    </section>
  )
}
