import { Download, ThumbsDown, ThumbsUp } from 'lucide-react'
import { useState } from 'react'
import {
  BenchmarkStatus,
  Modal,
  media,
  modelName,
  Status,
  sec,
  setupName,
  surfaceLimits,
  taskDetails,
  taskName,
  useLab,
  videoAvailable,
  when,
} from '../../shared'
import type { Trial } from '../../types'
import { TrialProfile } from '../profiles/TrialProfile'
import { Playback } from './Playback'
import { ratings, reviewHeader } from './review.styles'

export function Review({ r, turn, close }: { r: Trial; turn: number; close: () => void }) {
  const { presets, post, posting, setGroup, go, records, error } = useLab()
  const [preferred, change] = useState('motion')
  const kind = preferred === 'motion' && videoAvailable(r, 'motion') ? 'motion' : 'full'
  const path = media(r, 'result.json')
  function select(index: number) {
    go(`trial-${r.id}/io/${index}`)
  }
  function rate(rating: 'success' | 'failure') {
    post('rate', { id: r.id, rating: r.rating === rating ? null : rating })
  }
  const grouped = records.some((x) => x.group === r.group && x.id !== r.id)
  const times = r.amp1_timing
  return (
    <Modal
      title={r.instruction}
      close={close}
      size="wide"
      footer={
        <>
          <div className="inline assets">
            <a download href={path} className="link">
              <Download />
              JSON
            </a>
            {videoAvailable(r, kind) && (
              <a download href={media(r, `${kind}.mp4`)} className="link">
                MP4
              </a>
            )}
            {videoAvailable(r) && (
              <a download href={media(r, 'joints.jsonl')} className="link">
                관절
              </a>
            )}
            {r.scene === 'shirt' &&
              (r.controller === 'fingertips' || r.controller === 'sg2_wrist') &&
              (r.video_status === 'encoding' || videoAvailable(r)) && (
                <a download href={media(r, 'trajectory.npz')} className="link">
                  궤적
                </a>
              )}
          </div>
          <div css={ratings} className="inline ratings">
            {grouped && (
              <button
                type="button"
                onClick={() => {
                  setGroup(r.group)
                  go('compare')
                }}
              >
                묶음 비교
              </button>
            )}
            <button
              type="button"
              aria-pressed={r.rating === 'success'}
              disabled={posting}
              onClick={() => rate('success')}
            >
              <ThumbsUp />
              성공
            </button>
            <button
              type="button"
              aria-pressed={r.rating === 'failure'}
              disabled={posting}
              onClick={() => rate('failure')}
            >
              <ThumbsDown />
              실패
            </button>
          </div>
        </>
      }
    >
      <div css={reviewHeader} className="row review-header">
        <span>
          {r.example && 'SIM 검증 예시 · '}
          {setupName(r, presets)} · {modelName(r.model)} · {when(r.created)} <Status r={r} />
          {r.mode === 'real' && r.sg2_table && (
            <span className="muted"> · {surfaceLimits(r.sg2_table)}</span>
          )}
        </span>
        {r.task && (
          <span>
            {taskName(r.task)} · {taskDetails(r)} <BenchmarkStatus r={r} />
          </span>
        )}
      </div>
      {r.amp1_condition && (
        <details className="muted">
          <summary>
            {r.amp1_turn1_sha256
              ? `AMP1 첫 입력 ${r.amp1_turn1_sha256.slice(0, 10)}`
              : 'AMP1 첫 입력 해시 미기록'}
            {times &&
              ` · 경과 ${sec(r.elapsed_s)} · 모델 대기 ${sec(r.model_s)} · 동작 실행 ${sec(times.execution_s)}`}
          </summary>
          {times && (
            <p>
              호출당 모델 대기 중앙값 {sec(times.model_median_s)} · 경로 미리보기 {sec(times.preview_s)}{' '}
              · 실행 전 검사 {sec(times.planning_s)}
              {times.captures > 0 && (
                <>
                  {' '}
                  · 보정 관측 수집 {times.captures}회 {sec(times.capture_s)}
                  {times.warm_capture_median_s != null &&
                    ` (첫 수집 이후 중앙값 ${sec(times.warm_capture_median_s)})`}{' '}
                  · 관측 처리 {sec(times.processing_s)}
                </>
              )}
              <br />
              실제 경과 시간 기준입니다. 시뮬레이션 영상의 재생 시간과 다를 수 있습니다.
            </p>
          )}
          {r.amp1_turn1_sha256 && (
            <small style={{ overflowWrap: 'anywhere' }}>
              시스템 지침 · 첫 메시지 · 도구 SHA-256 {r.amp1_turn1_sha256}
            </small>
          )}
        </details>
      )}
      {(r.error || error) && <p className="red">{r.error || error}</p>}
      {r.video_error && <p className="red">{r.video_error}</p>}
      <TrialProfile trial={r} />
      <Playback
        r={r}
        kind={kind}
        change={change}
        select={select}
        expanded={Math.min(turn, r.turns.length)}
      />
    </Modal>
  )
}
