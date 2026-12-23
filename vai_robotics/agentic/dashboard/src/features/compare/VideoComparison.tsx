import { Pause, Play, RefreshCcw } from 'lucide-react'
import {
  BenchmarkStatus,
  media,
  modelName,
  Status,
  setupName,
  Tabs,
  taskDetails,
  taskName,
  useLab,
  videoAvailable,
  videoNotice,
  when,
} from '../../shared'
import { comparisonPlayer } from './compare.styles'
import type { ComparisonProps } from './trials'
import { useSynchronizedPlayback } from './useSynchronizedPlayback'

export function VideoComparison({ rows, varied }: ComparisonProps) {
  const { presets, openReview } = useLab()
  const {
    host,
    playing,
    kind,
    speed,
    issue,
    play,
    pause,
    reset,
    changeKind,
    changeSpeed,
    updatePlaying,
    mediaError,
  } = useSynchronizedPlayback(rows)
  const available = rows.filter((r) => videoAvailable(r, kind)).length
  return (
    <section css={comparisonPlayer} className="side-by-side" ref={host}>
      <div className="row subheading">
        <h2>영상 비교</h2>
        <Tabs
          label="비교할 영상"
          items={[
            ['motion', '동작만'],
            ['full', '전체'],
          ]}
          value={kind}
          onChange={changeKind}
        />
      </div>
      <div className="row playback-tools">
        <div className="inline">
          <button type="button" onClick={play} disabled={!available}>
            {playing ? <Pause /> : <Play />}
            {playing ? '일시 정지' : '동시 재생'}
          </button>
          <button
            type="button"
            className="icon"
            aria-label="처음으로"
            onClick={reset}
            disabled={!available}
          >
            <RefreshCcw />
          </button>
          <select aria-label="속도" value={speed} onChange={(e) => changeSpeed(Number(e.target.value))}>
            {[0.5, 1, 1.5, 2, 4].map((v) => (
              <option key={v} value={v}>
                {v}×
              </option>
            ))}
          </select>
        </div>
        <span className="muted">영상 {available}개</span>
      </div>
      {issue && <p className="red">{issue}</p>}
      <div className={`videos ${rows.length === 2 ? 'two' : ''}`}>
        {rows.map((r) => (
          <article className="panel" key={r.id}>
            <div className="screen">
              {videoAvailable(r, kind) ? (
                <video
                  key={kind}
                  controls
                  muted
                  playsInline
                  preload="metadata"
                  src={media(r, `${kind}.mp4`)}
                  poster={media(r, 'poster.jpg')}
                  aria-label={`${r.instruction} · ${setupName(r, presets)}`}
                  onLoadedMetadata={(e) => {
                    e.currentTarget.playbackRate = speed
                  }}
                  onPlay={updatePlaying}
                  onPause={updatePlaying}
                  onEnded={updatePlaying}
                  onError={mediaError}
                />
              ) : (
                <span role="status">
                  {videoNotice(r) || (kind === 'motion' ? '동작 영상이 없습니다.' : '영상이 없습니다.')}
                </span>
              )}
            </div>
            <button
              type="button"
              className="row plain"
              onClick={() => {
                pause()
                openReview(r.id)
              }}
            >
              <div>
                <b>{setupName(r, presets)}</b>
                {r.task && (
                  <small title={r.task ?? undefined}>
                    {taskName(r.task)} · {taskDetails(r)}
                  </small>
                )}
                {varied && <small title={r.instruction}>{r.instruction}</small>}
                <small>
                  {modelName(r.model)} · {r.repeat ? `반복 ${r.repeat}` : when(r.created)}
                </small>
              </div>
              <div className="video-results">
                <Status r={r} />
                <BenchmarkStatus r={r} />
              </div>
            </button>
          </article>
        ))}
      </div>
    </section>
  )
}
