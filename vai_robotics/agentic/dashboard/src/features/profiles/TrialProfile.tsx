import { useLab } from '../../shared'
import type { Trial } from '../../types'
import { brief } from './profile.styles'
import { display, invalid, summary } from './values'

export function TrialProfile({ trial: r }: { trial: Trial }) {
  const { s, catalog, post, posting, setPolicy, setDrafts, setModel, setInstruction, go } = useLab()
  const cfg = r.configuration
  if (!cfg) return null
  const options =
    r.mode === 'real'
      ? catalog.arm_presets
      : r.scene === 'tabletop'
        ? catalog.tabletop_presets
        : r.scene === 'robolab'
          ? catalog.droid_presets
          : catalog.presets
  const p = options.find((p) => p.id === cfg.preset)
  const previous =
    cfg.revision === 2 && r.scene === 'tabletop' && r.task_revision === 'google-tabletop-local-v2'
  const supported =
    !!p && !!p.controls && !invalid(p, cfg.parameters) && (cfg.revision === 3 || previous)
  const resettable = supported && r.mode === 'sim' && s.models.includes(r.model)
  async function load() {
    if (!cfg || !resettable) return
    const session = await post('session', {
      mode: 'sim',
      scene: r.scene,
      preset: cfg.preset,
      task: r.task ?? undefined,
      seed: r.seed ?? 0,
      variant: r.variant ?? 'default',
    })
    if (!session) return
    setPolicy(cfg.preset)
    setDrafts((prev) => ({
      ...prev,
      [cfg.preset]: previous ? { ...cfg.changes, motion: 'fixed' } : cfg.changes,
    }))
    setModel(r.model)
    setInstruction(r.instruction)
    go('lab')
  }
  return (
    <div css={brief}>
      <div className="row">
        <details>
          <summary>
            실험 조건 · {cfg.id.slice(0, 6)} · {Object.keys(cfg.changes).length}개 변경
          </summary>
          <small>
            {cfg.reference} · 원본 모델 {cfg.reference_model}
          </small>
          <p>{cfg.differences}</p>
          {previous && (
            <small>
              이전 기준(v2) · 고정 높이 공통 제어를 사용한 실험입니다. 다시 열면 이 동작 설정을
              유지합니다.
            </small>
          )}
          {cfg.source_revision && (
            <small style={{ overflowWrap: 'anywhere' }}>출처 버전 · {cfg.source_revision}</small>
          )}
          {cfg.scoring && (
            <small>언어 점수 · {cfg.scoring === 'rank' ? '모델 점수' : '토큰 로그 확률'}</small>
          )}
          {Object.entries(cfg.parameters).map(([key, value]) => {
            const field = p?.controls?.[key]
            return (
              <p key={key} className={key in cfg.changes ? 'changes' : ''}>
                <b>{field?.label ?? key}</b> ·{' '}
                {key in cfg.changes && `${display(field, cfg.baseline[key])} → `}
                {display(field, value)}
              </p>
            )
          })}
        </details>
        {resettable && (
          <button type="button" className="link accent" onClick={load} disabled={posting || s.busy}>
            같은 조건으로 SIM 세션 열기
          </button>
        )}
      </div>
      {Object.keys(cfg.changes).length > 0 && <span className="changes">{summary(p, cfg.changes)}</span>}
    </div>
  )
}
