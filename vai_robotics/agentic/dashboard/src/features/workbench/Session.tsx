import { useState } from 'react'
import { Modal, toggle, useLab } from '../../shared'
import type { State } from '../../types'
import { RoboLabSession } from '../robolab'
import { TabletopSession } from '../tabletop/TabletopSession'
import { switches } from './session.styles'

type Environment = State['mode'] | 'shirt' | 'robolab' | 'tabletop'

export function Session({ close, robolab }: { close: () => void; robolab?: boolean }) {
  const { s, post, posting, offline, go, setInstruction, error } = useLab()
  const [mode, change] = useState<Environment>(
    robolab ? 'robolab' : s.scene === 'arm' ? s.mode : s.scene,
  )
  const [inputs, setInputs] = useState(s.task ? s.default_inputs : (s.manual_inputs ?? s.inputs))
  const [confirm, setConfirm] = useState(false)
  const env = mode === 'shirt' ? 'sim' : mode
  const choices = s.input_options[mode]
  const blocked = offline || posting || s.busy || (mode === 'real' && (!s.real_enabled || !confirm))
  function changeEnvironment(value: string) {
    if (
      value !== 'sim' &&
      value !== 'shirt' &&
      value !== 'real' &&
      value !== 'robolab' &&
      value !== 'tabletop'
    )
      return
    change(value)
    setInputs(
      (mode === 'shirt' || mode === 'real') && (value === 'shirt' || value === 'real')
        ? inputs.filter((k) => k in s.input_options.real)
        : s.default_inputs,
    )
    setConfirm(false)
  }
  async function start() {
    if (blocked) return
    const state = await post('session', {
      mode: env,
      scene: mode === 'shirt' ? 'shirt' : 'arm',
      inputs,
    })
    if (state) {
      if (mode === 'real' || window.location.hash !== '#batch') go('lab')
      setInstruction('')
      close()
    }
  }
  const environment = (
    <label>
      실행 환경
      <select value={mode} onChange={(e) => changeEnvironment(e.target.value)}>
        <option value="shirt">티셔츠 조작 · SIM</option>
        <option value="tabletop">Tabletop · PyBullet</option>
        <option value="sim">양팔 제어 · SIM</option>
        <option value="robolab">RoboLab · Isaac Sim</option>
        <option value="real" disabled={!s.real_enabled}>
          실물 FFW-SG2{!s.real_enabled ? ' (--robot-ip 필요)' : ''}
        </option>
      </select>
    </label>
  )
  if (mode === 'robolab') return <RoboLabSession close={close}>{environment}</RoboLabSession>
  if (mode === 'tabletop') return <TabletopSession close={close}>{environment}</TabletopSession>
  return (
    <Modal
      title="새 세션"
      close={close}
      footer={
        <>
          <span className="muted">
            {mode === 'real' ? '실물의 현재 자세를 유지합니다.' : '시뮬레이션을 초기화합니다.'}
          </span>
          <button type="button" className="primary" disabled={blocked} onClick={start}>
            세션 시작
          </button>
        </>
      }
    >
      <div className="stack">
        {environment}
        <div className="row">
          <b>모델 입력</b>
          <div className="inline">
            <button type="button" className="link" onClick={() => setInputs(s.default_inputs)}>
              기본값
            </button>
            <button type="button" className="link" onClick={() => setInputs(['image'])}>
              이미지만
            </button>
            <button type="button" className="link" onClick={() => setInputs(Object.keys(choices))}>
              전체
            </button>
          </div>
        </div>
        <div css={switches} className="switches">
          {Object.entries(choices).map(([id, label]) => (
            <label key={id}>
              {label}
              <input
                type="checkbox"
                role="switch"
                aria-checked={inputs.includes(id)}
                checked={inputs.includes(id)}
                onChange={() => setInputs(toggle(inputs, id))}
              />
            </label>
          ))}
        </div>
        <p className="muted">
          지시와 출력 형식은 항상 전달합니다. 이전 지시와 동작에는 이미지를 포함하지 않습니다. 입력
          설정과 관계없이 녹화와 Safety Box 검사는 유지됩니다.
        </p>
        {mode === 'shirt' && (
          <p className="muted">
            AMP1은 실물 SG2와 공통인 항목만 사용합니다. 천 표본점, 파지 판정, 환경 설명 등 시뮬레이션
            전용 정보는 전달하지 않습니다. 다른 연구 정책은 프리셋의 관측 항목을 사용합니다.
          </p>
        )}
        {mode === 'real' && (
          <label className="warning">
            <input type="checkbox" checked={confirm} onChange={(e) => setConfirm(e.target.checked)} />{' '}
            작업 공간과 물리 E-stop을 확인했습니다. 실물 연속 실행을 누르면 각 계획이 자동으로
            실행됩니다.
          </label>
        )}
        {error && <p className="red">{error}</p>}
      </div>
    </Modal>
  )
}
