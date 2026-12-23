import { historyNames, modelName, sec } from '../../shared'
import type { Trial, Turn } from '../../types'
import { InputSummary } from './InputSummary'
import { JsonPane } from './JsonPane'
import { Attachments } from './ObservationImages'
import { stacked } from './observation.styles'
import { ToolCalls } from './ToolCalls'

const json = (v: unknown) => JSON.stringify(v, null, 2)
function formatted(text?: string) {
  if (!text) return
  try {
    return json(JSON.parse(text))
  } catch {
    return undefined
  }
}

export interface TurnSource
  extends Pick<
    Trial,
    'id' | 'model' | 'prompt' | 'schema' | 'inputs' | 'history_mode' | 'amp1' | 'astranomy' | 'limits'
  > {
  configuration?: Trial['configuration']
  tabletop?: unknown
  research?: unknown
  planner?: string
  camera?: string
  controller?: string
  robolab?: Record<string, unknown>
  task_revision?: string
  variant?: string
  thread?: { id?: string | null; earlier_turns: number; earlier_images: number }
}

export function TurnContent({
  trial: r,
  turn: t,
  pending,
}: {
  trial: TurnSource
  turn: Turn
  pending?: boolean
}) {
  const images = t.images ?? []
  const study = t.raw?.format === 'study'
  const output = t.raw?.output ?? json(t.proposal ?? t.plan ?? undefined)
  const input = t.raw?.input ?? [r.prompt, json(t.context)].filter(Boolean).join('\n')
  const results = {
    perception: t.perception,
    decision: t.decision,
    feedback: t.feedback,
    tool_calls: t.tool_calls,
    host_results: t.host_results,
    actual: t.actual,
    waypoints: t.waypoints,
    cloth_metrics: t.cloth_metrics,
    rejected: t.rejected,
    motion_start: t.motion_start,
    motion_end: t.motion_end,
  }
  const hasResult = Object.values(results).some((value) => value != null)
  const config = {
    model: r.model,
    configuration: r.configuration,
    tabletop: r.tabletop,
    research: r.research,
    limits: r.limits,
    planner: r.planner,
    inputs: r.inputs,
    camera: r.camera,
    controller: r.controller,
    history_mode: r.history_mode,
    ...(r.robolab ? { robolab: { ...r.robolab, revision: r.task_revision, variant: r.variant } } : {}),
    ...(r.amp1 ? { amp1: r.amp1 } : {}),
    ...(r.astranomy ? { astranomy: r.astranomy } : {}),
  }
  const failed = !pending && t.raw?.output == null && output == null
  return (
    <div css={stacked} className="io-grid">
      <div className="io-intro">
        <b>
          {modelName(r.model)}
          {r.planner && ` · ${r.planner}`}
          {r.history_mode && ` · ${historyNames[r.history_mode]}`}
        </b>
        <span>
          {pending ? '응답 대기 중' : `모델 대기 ${sec(t.model_s)}`}
          {t.control_step != null && ` · 제어 ${t.control_step}스텝`}
          {r.limits && ` · 호출 한도 ${r.limits.turns}회`}
        </span>
      </div>
      {r.thread && (
        <div className="thread-info">
          <b>{r.thread.earlier_turns ? 'Codex 대화 이어가기' : '새 Codex 대화'}</b>
          {r.thread.earlier_turns > 0 && (
            <p>
              이 스레드의 이전 {r.thread.earlier_turns}턴에 이미지 {r.thread.earlier_images}장을
              보냈습니다. 아래는 이번 호출에 추가한 입력입니다.
            </p>
          )}
          {r.thread.id && <small>스레드 ID · {r.thread.id}</small>}
        </div>
      )}
      <div>
        <InputSummary turn={t} />
        {!!images.length && (
          <Attachments id={r.id} images={images} views={t.image_views} step={t.control_step} />
        )}
        <JsonPane
          label="입력 프롬프트"
          initial={study ? 'json' : 'raw'}
          views={[
            { id: 'raw', title: t.raw?.input == null ? '복원본' : '원문', value: input },
            {
              id: 'json',
              title: study ? '요청 JSON' : '상태 JSON',
              value: study ? formatted(input) : json(t.context),
            },
            {
              id: 'schema',
              title: study ? '도구 정의' : '출력 스키마',
              value: json(t.schema ?? r.schema),
            },
            { id: 'config', title: '실험 설정', value: json(config) },
          ]}
        />
        <small className="note">
          {t.raw?.input == null
            ? '원문이 없어 저장된 지시와 상태로 복원한 입력입니다.'
            : study
              ? `연구 실행기가 전달한 요청입니다. 이미지 데이터는 저장된 파일명으로 표시합니다.${r.planner === 'Codex' ? ' Codex는 이 입력을 변환하고 자체 환경 안내와 도구 설명을 추가합니다.' : ''}`
              : r.planner === 'Codex'
                ? 'Codex에 전달한 텍스트입니다. 출력 스키마와 이미지는 별도 인자입니다.'
                : r.planner === 'ChatCompletions'
                  ? 'user 메시지의 텍스트입니다. 출력 스키마가 포함되며 첨부 이미지는 텍스트 뒤에 전달합니다.'
                  : '모델 호출 직전에 기록한 입력입니다.'}
        </small>
      </div>
      <div>
        <ToolCalls id={r.id} turn={t} />
        {pending && output == null ? (
          <p className="muted">모델이 응답하면 여기에 표시합니다.</p>
        ) : (
          <>
            <JsonPane
              label="모델 응답"
              initial="raw"
              views={[
                {
                  id: 'raw',
                  title: t.raw?.output == null && !failed ? '복원본' : '원문',
                  value: output,
                },
                { id: 'json', title: 'JSON', value: formatted(output) },
                { id: 'applied', title: '실행 계획', value: t.plan ? json(t.plan) : undefined },
                { id: 'result', title: '실행 결과', value: hasResult ? json(results) : undefined },
              ]}
            />
            {t.raw?.output == null && !failed && (
              <small className="note">원문이 없어 저장된 제안이나 실행 계획으로 복원했습니다.</small>
            )}
            {t.rejected ? (
              <p className="red">실행 전 거부 · {t.rejected}</p>
            ) : (
              t.plan && (
                <p className="note">
                  {study
                    ? `로봇 동작 ${t.actual?.length ?? 0}스텝`
                    : `동작 요청 ${t.plan.actions.length}개${t.actual ? ` · 실행 기록 ${t.actual.length}개` : ''}`}
                  {t.motion_start != null &&
                    t.motion_end != null &&
                    ` · 동작 ${sec(t.motion_end - t.motion_start)}`}
                  {t.plan.assessment && ` · 모델 판단 ${t.plan.assessment}`}
                </p>
              )
            )}
          </>
        )}
      </div>
    </div>
  )
}
