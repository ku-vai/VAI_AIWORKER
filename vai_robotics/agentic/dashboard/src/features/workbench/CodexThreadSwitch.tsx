import { switches } from './session.styles'

interface Props {
  checked: boolean
  change: (value: boolean) => void
}

export function CodexThreadSwitch({ checked, change }: Props) {
  return (
    <div css={switches} className="thread-option">
      <label>
        Codex 대화 유지
        <input
          type="checkbox"
          role="switch"
          aria-checked={checked}
          aria-describedby="thread-note"
          checked={checked}
          onChange={(e) => change(e.target.checked)}
        />
      </label>
      <small id="thread-note">
        직접 설정에만 적용됩니다. 실행마다 새 대화를 열고 같은 실행의 이전 응답과 이미지를 유지합니다.
        대화는 로컬에 저장될 수 있습니다.
      </small>
    </div>
  )
}
