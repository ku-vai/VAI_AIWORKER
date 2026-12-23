import {
  cameraLabel,
  historyNames,
  Icon,
  inputEnvironment,
  modelName,
  sec,
  setupName,
  taskDetails,
  taskName,
  useLab,
} from '../../shared'
import type { Trial } from '../../types'
import { decisionLimit, summary } from '../profiles/values'
import { statsPanel } from './compare.styles'
import { type ComparisonProps, groupTrials, summarize } from './trials'

function instructionOf(r: Trial) {
  return r.seed_count && (r.task_default ?? r.instruction === r.task_instruction)
    ? '배치별 기본 지시'
    : r.instruction
}

export function Stats({ rows, varied }: ComparisonProps) {
  const { presets, s, catalog } = useLab()
  const visualSkill = rows.some((r) => r.skill_s != null)
  const benchmark = rows.some((r) => r.task)
  const groups = groupTrials(rows, (r) =>
    JSON.stringify([
      instructionOf(r),
      r.model,
      !!r.example,
      r.scene,
      r.controller,
      r.mode,
      r.preset,
      r.amp1_condition,
      r.amp1_turn1_sha256,
      r.local_kernel?.sdk_bridge_sha256,
      r.local_kernel?.sha256,
      r.local_kernel?.sensor_requests_per_cell,
      r.configuration?.id,
      r.configuration?.scoring,
      !!r.persistent,
      r.history_mode,
      r.inputs,
      r.camera_views,
      r.task,
      r.task_revision,
      r.limits?.turns,
      r.limits?.steps,
      r.seed_count ? [r.seed_start, r.seed_count] : r.seed,
      r.variant,
    ]),
  )
  const stats = [...groups.values()].map(summarize)
  const max = Math.max(
    0.1,
    ...stats.map(({ means }) => (means ? means.wait + means.skill + means.motion : 0)),
  )
  return (
    <section css={statsPanel} className="panel padded stats">
      <div className="row">
        <h2>정책별 결과</h2>
        <div className="inline legend">
          <span>모델 대기</span>
          {visualSkill && <span className="skill">집기 예측</span>}
          <span>로봇 동작</span>
        </div>
      </div>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              {varied && <th>작업 지시</th>}
              <th>정책 및 과제</th>
              <th>모델</th>
              <th>완료 / 실행</th>
              {benchmark && <th>과제 성공 / 판정</th>}
              <th>{benchmark ? '수동 성공 / 평가' : '성공 / 평가'}</th>
              <th>평균 호출</th>
              <th>평균 소요 시간</th>
              <th>모델 대기</th>
              {visualSkill && <th>집기 예측</th>}
              <th>로봇 동작</th>
            </tr>
          </thead>
          <tbody>
            {stats.map(({ r, completed, metric, official, means, encoding }) => {
              const preset =
                r.scene === 'tabletop'
                  ? catalog.tabletop_presets.find((p) => p.id === r.preset)
                  : r.preset
                    ? presets[r.preset]
                    : undefined
              const options = s.input_options[inputEnvironment(r)] ?? {}
              const inputs =
                [
                  preset?.effort,
                  ...(r.inputs?.map((k) =>
                    k === 'image' && r.camera_views?.length
                      ? r.camera_views.map(cameraLabel).join(' + ')
                      : options[k] || k,
                  ) ?? []),
                ]
                  .filter(Boolean)
                  .join(' · ') || '—'
              return (
                <tr key={r.id}>
                  {varied && <td title={instructionOf(r)}>{instructionOf(r)}</td>}
                  <td>
                    <div className="inline">
                      <Icon preset={preset} small />
                      <div>
                        <b>{setupName(r, presets)}</b>
                        {r.amp1_turn1_sha256 && (
                          <small title={r.amp1_turn1_sha256}>
                            첫 입력 {r.amp1_turn1_sha256.slice(0, 10)}
                          </small>
                        )}
                        {r.configuration && (
                          <small>
                            {r.scene === 'tabletop' &&
                              r.configuration.revision === 2 &&
                              '고정 높이 · v2 · '}
                            {summary(preset, r.configuration.changes)}
                          </small>
                        )}
                        {r.task && (
                          <small title={[r.task, r.task_revision].filter(Boolean).join(' · ')}>
                            {r.task_title ?? taskName(r.task)} ·{' '}
                            {r.seed_count && r.seed_start != null
                              ? `시드 ${r.seed_start}~${r.seed_start + r.seed_count - 1}`
                              : taskDetails(r)}
                          </small>
                        )}
                        {r.history_mode && !r.persistent && (
                          <small>{historyNames[r.history_mode]}</small>
                        )}
                        <small title={inputs}>{inputs}</small>
                        {r.limits && (
                          <small>
                            {decisionLimit(preset, r.configuration?.parameters) ||
                              `호출 한도 ${r.limits.turns}회`}
                          </small>
                        )}
                      </div>
                    </div>
                  </td>
                  <td>{modelName(r.model)}</td>
                  <td>{completed}</td>
                  {benchmark && <td>{r.task ? official : '—'}</td>}
                  <td>{metric}</td>
                  <td>{means ? `${means.calls.toFixed(1)}회` : '—'}</td>
                  <td>
                    {means ? (
                      <>
                        <svg className="bar-chart" viewBox="0 0 120 8" role="img">
                          <title>
                            평균 모델 대기 {sec(means.wait)}, 집기 예측 {sec(means.skill)}, 로봇 동작{' '}
                            {sec(means.motion)}
                          </title>
                          <rect width={(120 * means.wait) / max} height="8" fill="#7363e3" />
                          <rect
                            x={(120 * means.wait) / max}
                            width={(120 * means.skill) / max}
                            height="8"
                            fill="#e59a35"
                          />
                          <rect
                            x={(120 * (means.wait + means.skill)) / max}
                            width={(120 * means.motion) / max}
                            height="8"
                            fill="#1aba9a"
                          />
                        </svg>
                        <small>{sec(means.full)} 전체 영상</small>
                      </>
                    ) : encoding ? (
                      '영상 저장 중'
                    ) : (
                      '—'
                    )}
                  </td>
                  <td>{means ? sec(means.wait) : '—'}</td>
                  {visualSkill && <td>{means?.skill ? sec(means.skill) : '—'}</td>}
                  <td>{means ? sec(means.motion) : '—'}</td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
      <small>
        평균은 영상 저장이 끝난 완료 건만 계산합니다.{' '}
        {benchmark
          ? '과제 자동 판정과 사용자의 수동 평가를 따로 집계합니다.'
          : '성공은 사용자가 평가한 기록만 집계합니다.'}
      </small>
    </section>
  )
}
