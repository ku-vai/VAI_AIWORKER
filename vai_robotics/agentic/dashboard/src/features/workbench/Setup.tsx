import { Play } from 'lucide-react'
import { useEffect, useState } from 'react'
import { environment, selectedWrists, useLab } from '../../shared'
import { ConditionPicker, Conditions, ModelPicker, Models } from '../batch'
import { SeedSweep } from '../batch/SeedSweep'
import { Variants } from '../profiles/Variants'
import { decisionLimit, ordered, unsupported } from '../profiles/values'
import { CodexThreadSwitch } from './CodexThreadSwitch'
import { RealBudget, useRealBudget } from './RealBudget'
import { SingleSettings } from './SingleSettings'
import { setup } from './setup.styles'

type Picker = 'models' | 'setups'

export function Setup({ batch }: { batch: boolean }) {
  const {
    s,
    post,
    posting,
    offline,
    models,
    model,
    setups,
    drafts,
    variants,
    savedOrder,
    repeats,
    seedCount,
    policy,
    wristCameras,
    extraTasks,
    instruction,
    presets,
    budgets,
    setBudgets,
  } = useLab()
  const [popup, setPopup] = useState<Picker | null>(null)
  const close = () => setPopup(null)
  useEffect(() => {
    if (!batch) setPopup(null)
  }, [batch])
  const droid = s.scene === 'robolab'
  const benchmark = droid || s.scene === 'tabletop'
  const taskCount = benchmark && batch ? extraTasks.length + 1 : 1
  const conditions = ordered(setups, variants, savedOrder)
  const setupIds = s.supports_policies
    ? batch
      ? conditions.map((v) => v.preset)
      : [policy]
    : ['manual']
  const sweeping = batch && s.scene === 'tabletop'
  const seeds = sweeping ? seedCount : 1
  const badSeed =
    !Number.isInteger(seeds) || seeds < 1 || seeds > 50 || (s.seed ?? 0) + seeds > 2147483648
  const maxCount = sweeping ? 1200 : 30
  const count =
    batch && !badSeed ? taskCount * setupIds.length * models.length * repeats * seeds : batch ? 0 : 1
  const real = s.mode === 'real'
  const sg2 = real || (!batch && s.scene === 'shirt' && presets[policy]?.policy === 'amp1')
  const hasImage = (s.manual_inputs ?? s.inputs).includes('image')
  const selected = batch ? models : [model]
  const codex = !real && selected.length > 0 && selected.every((id) => id && !id.startsWith('api/'))
  const canPersist = codex && setupIds.includes('manual')
  const [persistent, setPersistent] = useState(false)
  useEffect(() => {
    if (!canPersist) setPersistent(false)
  }, [canPersist])
  const thread = canPersist && <CodexThreadSwitch checked={persistent} change={setPersistent} />
  const agent = setupIds.map((id) => presets[id]).find((p) => p?.policy === 'agentic')
  const setBudget = (value: string) => setBudgets((old) => ({ ...old, [s.scene]: value }))
  const budget = budgets[s.scene] ?? String(agent?.limits?.turns ?? '')
  const max = agent?.max_turns ?? 0
  const editing = !!agent && max > 0 && !real
  const realBudget = useRealBudget()
  const invalid = sg2
    ? realBudget.invalid
    : editing && (!/^\d+$/.test(budget) || +budget < 1 || +budget > max)
  const limits = sg2
    ? { turns: +realBudget.turns, steps: +realBudget.steps }
    : (presets[setupIds[0]]?.limits ?? s.limits)
  const steps = real && agent ? Math.min(limits.turns, limits.steps ?? limits.turns) : limits.steps
  const studyLimit = !batch && decisionLimit(presets[policy], drafts[policy])
  const limitText = studyLimit
    ? `${studyLimit} · 전체 호출 상한 ${limits.turns}회`
    : editing
      ? `최대 ${budget}회 호출 · ${droid ? '과제 종료 시 중단' : '호출당 목표 1개'}`
      : `최대 ${limits.turns}회 호출 · ${steps == null ? '과제별 스텝 한도' : `${steps}개 동작`}`
  const missingCamera =
    (droid && !s.inputs.includes('image') && setupIds.some((id) => id !== 'manual')) ||
    ((real || s.scene === 'shirt') &&
      !hasImage &&
      setupIds.some((id) => presets[id]?.policy === 'amp1' && presets[id].calibration))
  const incompatible =
    s.supports_policies &&
    (batch
      ? variants.some((v) => unsupported(v.settings, selected))
      : unsupported(drafts[policy] ?? {}, selected))
  const blocked =
    posting ||
    s.busy ||
    offline ||
    invalid ||
    incompatible ||
    missingCamera ||
    (benchmark ? real || !s.task : !s.wrist_bounds_mm) ||
    (batch ? !models.length : !model) ||
    !instruction.trim() ||
    !count ||
    count > maxCount ||
    (real && (!s.real_enabled || batch))
  async function run() {
    if (blocked) return
    const started = await post('run', {
      session: s.session,
      instruction,
      models: selected,
      ...(real ? { real_execution: 'continuous' } : {}),
      ...(sg2 ? { real_turns: +realBudget.turns, real_steps: +realBudget.steps } : {}),
      ...(sg2 && presets[policy]?.wrist_cameras && hasImage
        ? { wrist_cameras: selectedWrists(presets[policy], wristCameras) }
        : {}),
      ...(canPersist && persistent ? { persistent: true } : {}),
      ...(editing && +budget !== agent?.limits?.turns ? { agentic_turns: +budget } : {}),
      compare: batch,
      ...(seeds > 1 ? { seed_count: seeds } : {}),
      repeats: batch ? repeats : 1,
      ...(s.supports_policies
        ? batch
          ? variants.length
            ? { variants: conditions }
            : { presets: setups }
          : { preset: policy, settings: drafts[policy] }
        : {}),
      ...(batch && benchmark ? { tasks: [s.task, ...extraTasks] } : {}),
    })
    if (started) setPersistent(false)
  }

  return (
    <section css={setup} className="panel setup">
      <div className="row">
        <h2>{batch ? '비교 설정' : '단일 실행'}</h2>
        <span className="muted">{environment(s)}</span>
      </div>
      <fieldset disabled={s.busy || posting}>
        {batch ? (
          <>
            {s.supports_policies ? (
              <>
                <Conditions open={() => setPopup('setups')} />
                <Variants />
              </>
            ) : (
              <p className="muted">양팔 제어에서는 직접 설정으로 모델과 반복 횟수를 비교합니다.</p>
            )}
            <Models open={() => setPopup('models')} />
            {sweeping && <SeedSweep />}
            {thread}
          </>
        ) : (
          <SingleSettings>{thread}</SingleSettings>
        )}
        {sg2 && <RealBudget value={realBudget} />}
        {editing && (
          <div className="agent-budget">
            <label htmlFor="agent-budget">
              Agentic 호출 한도
              <small>실행당 1~{max}회 · 호출이 많아지면 사용량과 시간이 늘어납니다.</small>
              {droid && <small>거절된 요청과 재시도도 포함합니다.</small>}
            </label>
            <input
              type="number"
              inputMode="numeric"
              min={1}
              max={max}
              step={1}
              id="agent-budget"
              value={budget}
              aria-invalid={invalid}
              onChange={(e) => setBudget(e.target.value)}
            />
            {agent?.limits && (
              <div className="inline budget-options">
                {agent.reference_turns && (
                  <button
                    type="button"
                    className="link accent"
                    onClick={() => setBudget(String(agent.reference_turns))}
                  >
                    NVIDIA 기준 {agent.reference_turns}회
                  </button>
                )}
                <button
                  type="button"
                  className="link accent"
                  onClick={() => setBudget(String(agent.limits?.turns))}
                >
                  기본값 {agent.limits.turns}회
                </button>
              </div>
            )}
          </div>
        )}
        <div className="run-foot">
          <p
            className={`hint ${count > maxCount || badSeed || invalid ? 'red' : ''}`}
            title={batch ? '실행마다 해당 정책의 한도가 적용됩니다.' : limitText}
          >
            {badSeed
              ? '배치 수는 1~50 사이 정수로 입력하세요. 마지막 시드는 2147483647까지 가능합니다.'
              : incompatible
                ? '선택한 조건에 /completions 지원 API 모델이 필요합니다.'
                : invalid
                  ? `한도는 1~${sg2 ? realBudget.max : max} 사이의 정수로 입력하세요.`
                  : missingCamera
                    ? '연구 정책을 사용하려면 카메라를 켜고 새 세션을 시작하세요.'
                    : count > maxCount
                      ? `한 번에 ${maxCount}회까지 가능합니다.`
                      : !count
                        ? '비교할 정책과 모델을 선택하세요.'
                        : batch
                          ? `과제 ${taskCount}개 × 조건 ${setupIds.length}개 × 모델 ${models.length}개${seeds > 1 ? ` × 배치 ${seeds}개` : ''} × ${repeats}회`
                          : limitText}
          </p>
          <button type="button" id="run" onClick={run} className="primary launch" disabled={blocked}>
            <Play fill="currentColor" />
            {batch ? `비교 실행 · ${count}회` : real ? '실물 연속 실행' : '실험 실행'}
          </button>
        </div>
      </fieldset>
      {popup === 'models' && <ModelPicker close={close} />}
      {popup === 'setups' && <ConditionPicker close={close} />}
    </section>
  )
}
