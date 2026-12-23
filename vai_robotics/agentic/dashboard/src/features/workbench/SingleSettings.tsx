import type { ReactNode } from 'react'
import {
  cameraLabel,
  historyDescriptions,
  historyFor,
  historyNames,
  Icon,
  inputEnvironment,
  modelName,
  selectedWrists,
  surfaceLimits,
  title,
  toggle,
  useLab,
} from '../../shared'
import { SingleProfile } from '../profiles/SingleProfile'
import { AmpConditions, SensorCheck } from './AmpConditions'
import { sessionInfo } from './setup.styles'

function PolicySelect() {
  const { catalog, policy, setPolicy, s } = useLab()
  return (
    <label>
      정책 프리셋
      <select value={policy} onChange={(e) => setPolicy(e.target.value)}>
        {s.scene !== 'tabletop' && <option value="manual">직접 설정 · 기본 제어</option>}
        {catalog.studies.map((study) => (
          <optgroup key={study.id} label={study.label}>
            {catalog.presets
              .filter((p) => p.study === study.id)
              .map((p) => (
                <option key={p.id} value={p.id}>
                  {p.label}
                </option>
              ))}
          </optgroup>
        ))}
      </select>
    </label>
  )
}

export function SingleSettings({ children }: { children: ReactNode }) {
  const { s, model, setModel, policy, presets, catalog, wristCameras, setWristCameras } = useLab()
  const preset = s.supports_policies ? presets[policy] : undefined
  const history = preset && historyFor(preset, model)
  const inputLabels = s.input_options[inputEnvironment(s)] ?? {}
  const droid = s.scene === 'robolab'
  const real = s.mode === 'real'
  const ampSg2 = preset?.policy === 'amp1' && (real || s.scene === 'shirt')
  const sessionInputs = s.manual_inputs ?? s.inputs
  const inputs = ampSg2
    ? sessionInputs.filter((id) => id in s.input_options.real)
    : preset && !real
      ? preset.inputs
      : sessionInputs
  const wrists = (real || ampSg2) && inputs.includes('image') ? preset?.wrist_cameras : undefined
  const selected = preset ? selectedWrists(preset, wristCameras) : []
  const labels = inputs.map((id) =>
    wrists && id === 'image' ? `${cameraLabel(s.camera)} 카메라` : (inputLabels[id] ?? id),
  )
  if (droid && preset?.native) {
    labels.push('말단 자세 · 그리퍼')
    if (preset.policy !== 'amp1' && preset.depth) labels.push('깊이 영상')
    if (preset.policy !== 'amp1' && (preset.depth || preset.geometry?.includes('camera')))
      labels.push('카메라 보정')
  }
  if (preset?.policy === 'amp1') {
    if (preset.calibration) labels.push('카메라 보정')
    if (preset.depth) labels.push('깊이 · 포인트 클라우드')
    if (preset.perception) labels.push('물체 인식')
  }
  return (
    <>
      <label>
        실행 모델
        <select value={model} onChange={(e) => setModel(e.target.value)}>
          {s.models.map((id) => (
            <option key={id} value={id}>
              {modelName(id)}
            </option>
          ))}
        </select>
      </label>
      {s.supports_policies && <PolicySelect />}
      {preset?.policy === 'amp1' && <AmpConditions />}
      {preset?.controls && <SingleProfile key={preset.id} p={preset} />}
      <div css={sessionInfo}>
        <div className="box">
          <div className="inline">
            <Icon preset={preset} small />
            <b>{preset?.policy === 'amp1' ? '관측과 제어' : title(preset)}</b>
            {preset && (
              <span className="muted">
                {s.scene === 'tabletop'
                  ? 'UR5e'
                  : preset.control_hz
                    ? `${preset.control_hz} Hz`
                    : real
                      ? '실물 SG2'
                      : 'SG2 SIM'}{' '}
                · {preset.effort}
              </span>
            )}
          </div>
          {preset && <p>{preset.description}</p>}
          {droid && preset?.task_revision && (
            <small>
              {preset.python ? `ml-amp ${preset.revision?.slice(0, 7)} · ` : ''}
              RoboLab {preset.task_revision.slice(0, 7)} · 선택한 모델로 1회 실행합니다.
            </small>
          )}
          {preset?.policy === 'amp1' && (
            <small title={preset.system_sha256}>
              Apple 원본 프롬프트 · ml-amp {preset.revision?.slice(0, 7)} · {preset.harness}
              <br />
              지시는 ep.observe()로 읽고, show 또는 view_image로 요청한 이미지만 모델에 전달합니다.
              {ampSg2 && ' 양팔은 같은 SDK로 TCP 위치와 회전, 그리퍼 목표를 지정합니다.'}
              {ampSg2 && real && ' 원문에는 시뮬레이션이라고 쓰여 있으며 관측에 실물 여부를 표시합니다.'}
            </small>
          )}
          {preset?.policy === 'amp1' && !droid && catalog.local_kernel && (
            <small title={catalog.local_kernel.sha256}>
              커널 {catalog.local_kernel.sha256.slice(0, 8)}
              {catalog.local_kernel.sensor_requests_per_cell === null &&
                ' · 셀당 센서 조회 횟수 제한 없음'}
            </small>
          )}
          {preset && real && !wrists && !ampSg2 && (
            <small>
              실물 SG2 적용형 · {preset.policy === 'agentic' ? '호출당 동작 1개' : '손목·그리퍼 제어'} ·
              세션 입력 사용
            </small>
          )}
          {preset && s.scene === 'shirt' && !ampSg2 && (
            <small>FFW-SG2용 변형 · 양팔 제어용 지침과 동작 형식을 사용합니다.</small>
          )}
          {!preset && droid && <p>모델이 이동량, 회전량, 그리퍼 명령을 직접 출력합니다.</p>}
          <div className="sensors">
            {labels.length ? labels.map((label) => <span key={label}>{label}</span>) : '작업 지시만'}
          </div>
          {ampSg2 && !wrists && <small>세션의 카메라 입력이 꺼져 있습니다.</small>}
          {wrists && (
            <fieldset className="wrist-views">
              <legend>
                {preset?.policy === 'amp1' ? '에이전트가 조회할 수 있는 카메라' : '관측에 사용할 카메라'}
              </legend>
              {wrists
                .filter((id) => id !== s.camera)
                .map((id) => (
                  <label key={id}>
                    <input
                      type="checkbox"
                      checked={selected.includes(id)}
                      onChange={() => setWristCameras(toggle(selected, id))}
                    />
                    {cameraLabel(id)}
                  </label>
                ))}
            </fieldset>
          )}
          {wrists && preset?.policy === 'amp1' && (
            <>
              <small aria-live="polite">
                모델에 공개할 카메라 ·{' '}
                {[s.camera, ...wrists.filter((name) => name !== s.camera && selected.includes(name))]
                  .map(cameraLabel)
                  .join(' + ')}
              </small>
              {real && (
                <SensorCheck
                  key={[s.session, preset.id, ...selected].join('/')}
                  preset={preset}
                  wrists={selected}
                />
              )}
            </>
          )}
        </div>
        <p className="muted">
          {s.scene === 'tabletop'
            ? '매번 같은 시드로 시작합니다. 물체의 최종 위치로 과제 성공 여부를 판정합니다.'
            : droid
              ? '매번 같은 시드로 시작합니다. RoboLab이 과제의 성공 조건을 자동으로 판정합니다.'
              : real
                ? '현재 자세에서 이어서 실행합니다. 정책을 바꿔도 세션과 관측 설정을 유지합니다.'
                : (preset?.id ?? null) !== s.preset
                  ? '정책을 바꾸면 시뮬레이션을 초기화하고 새 세션에서 실행합니다.'
                  : '현재 자세에서 이어서 실행합니다.'}
        </p>
      </div>
      {history && (
        <div className="policy-history">
          <b>이력 방식 · {historyNames[history]}</b>
          <small>
            {preset?.controls
              ? '선택한 정책에 필요한 관측과 실행 기록만 각 호출에 포함합니다.'
              : real && history === 'tool_transcript'
                ? '매 호출에 이전 도구 요청과 결과, 현재 선택한 관측을 첨부합니다.'
                : preset?.python
                  ? history === 'codex_thread'
                    ? '한 실험 동안 같은 Codex 대화와 Python 환경을 유지합니다. 도구 결과와 이미지는 해당 호출에 연결합니다.'
                    : 'Python 변수와 도구 실행 결과를 유지합니다. 이미지는 모델이 조회한 뒤 전달됩니다.'
                  : historyDescriptions[history]}
          </small>
          {preset?.policy === 'amp1' && !model.startsWith('api/') && (
            <small>
              Codex는 자체 환경 안내와 도구 설명을 추가합니다. 논문과 모델 실행 조건이 다릅니다.
            </small>
          )}
        </div>
      )}
      {real && (
        <p className="notice warning">
          <strong>
            {s.sg2_table
              ? `손목 Safety Box · ${surfaceLimits(s.sg2_table)}`
              : '작업대 높이 미설정 · 손목 Safety Box만으로는 손끝의 접촉을 막지 못합니다.'}
          </strong>{' '}
          {s.sg2_table?.fingertip_clearance_mm === 0 && <strong>손끝의 추가 여유는 0 mm입니다. </strong>}
          실제 접촉은 감지하지 못합니다. 검사에 통과한 계획은 추가 승인 없이 이어집니다. 이 탭을 활성
          상태로 유지하세요. 웹 정지는 통신에 의존합니다. 작업 공간과 물리 E-stop을 먼저 확인하세요.
        </p>
      )}
      {children}
    </>
  )
}
