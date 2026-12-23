import { Check, Clock, Play, VideoOff } from 'lucide-react'
import {
  BenchmarkStatus,
  Empty,
  media,
  modelName,
  Status,
  sec,
  setupName,
  taskDetails,
  taskName,
  useLab,
  videoAvailable,
  videoNotice,
  when,
} from '../../shared'
import type { Trial } from '../../types'
import { cards } from './cards.styles'

export function Cards({ records, compact = false }: { records: Trial[]; compact?: boolean }) {
  const { presets, openReview, picked, select } = useLab()
  if (!records.length)
    return (
      <Empty>
        {compact
          ? '실험을 실행하면 영상과 결과가 이곳에 표시됩니다.'
          : '해당 조건의 실행 기록이 없습니다.'}
      </Empty>
    )
  return (
    <div css={cards} className="cards">
      {records.map((r) => (
        <article
          className={`card panel ${!compact && picked.includes(r.id) ? 'picked' : ''}`}
          key={r.id}
        >
          <button type="button" className="card-open" onClick={() => openReview(r.id)}>
            <div className="thumb">
              {videoAvailable(r) ? (
                <>
                  <img loading="lazy" alt="" src={media(r, 'poster.jpg')} />
                  <span className="time">{r.motion_s ? sec(r.motion_s) : '동작 없음'}</span>
                  <span className="hover-play">
                    <Play fill="currentColor" />
                  </span>
                </>
              ) : (
                <span className="inline">
                  {r.video_status === 'encoding' ? <Clock /> : <VideoOff />}
                  {videoNotice(r) || '영상 없음'}
                </span>
              )}
            </div>
            <div className="card-text">
              <div className="row">
                <strong title={r.instruction}>{r.instruction}</strong>
                <Status r={r} />
              </div>
              {r.task ? (
                <>
                  <div className="row benchmark">
                    <span title={r.task ?? undefined}>{r.task_title || taskName(r.task)}</span>
                    <BenchmarkStatus r={r} />
                  </div>
                  <small>
                    {setupName(r, presets)} · {taskDetails(r)}
                  </small>
                </>
              ) : (
                <span>{setupName(r, presets)}</span>
              )}
              <small className="row">
                {r.example ? 'SIM 검증 예시 · ' : ''}
                {modelName(r.model)}
                <time dateTime={r.created}>{when(r.created)}</time>
              </small>
            </div>
          </button>
          {!compact && (
            <button
              type="button"
              className="card-select icon"
              aria-label={`${r.instruction} 비교 선택`}
              aria-pressed={picked.includes(r.id)}
              disabled={!picked.includes(r.id) && picked.length >= 4}
              onClick={() => select(r.id)}
            >
              <Check />
            </button>
          )}
        </article>
      ))}
    </div>
  )
}
