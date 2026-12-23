import { useRef, useState } from 'react'
import { AmpProgress, media, sec, Tabs, videoAvailable, videoNotice } from '../../shared'
import type { Trial } from '../../types'
import { reviewGrid, scrollChat } from './review.styles'
import { Thread } from './Thread'
import { TurnNavigation } from './TurnNavigation'

const assessments: Record<string, string> = {
  satisfied: '달성',
  partial: '부분 달성',
  blocked: '미달성',
}

type Props = {
  r: Trial
  kind: 'motion' | 'full'
  change: (kind: string) => void
  expanded: number
  select: (index: number) => void
}
export function Playback({ r, kind, change, select, expanded }: Props) {
  const [issue, setIssue] = useState('')
  const [speed, setSpeed] = useState(1),
    [time, setTime] = useState(0)
  const ready = videoAvailable(r, kind)
  const video = useRef<HTMLVideoElement>(null)
  function seek(t: number) {
    const player = video.current
    if (player) {
      player.currentTime = t
      player.play().catch(() => setIssue('영상을 재생할 수 없습니다.'))
    }
  }

  return (
    <>
      {issue && <p className="red">{issue}</p>}{' '}
      <div css={reviewGrid} className="review-grid">
        <div>
          <div className="screen">
            {ready ? (
              <video
                controls
                muted
                playsInline
                ref={video}
                src={media(r, `${kind}.mp4`)}
                onLoadedMetadata={(e) => {
                  e.currentTarget.playbackRate = speed
                }}
                onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
              />
            ) : (
              <span role="status">{videoNotice(r) || '영상이 없습니다.'}</span>
            )}
          </div>
          {ready && (
            <div className="row playback-tools">
              {r.motion_s > 0 ? (
                <Tabs
                  items={[
                    ['motion', '동작만'],
                    ['full', '전체'],
                  ]}
                  label="영상 종류"
                  value={kind}
                  onChange={change}
                />
              ) : (
                <span>동작 없음</span>
              )}
              <select
                aria-label="재생 속도"
                value={speed}
                onChange={(e) => {
                  const v = +e.target.value
                  setSpeed(v)
                  if (video.current) video.current.playbackRate = v
                }}
              >
                {[0.5, 1, 1.5, 2, 4].map((v) => (
                  <option key={v} value={v}>
                    {v}×
                  </option>
                ))}
              </select>
            </div>
          )}
          {r.task_instruction && r.task_instruction !== r.instruction && (
            <p className="muted">평가 기준 지시문 · {r.task_instruction}</p>
          )}
          <dl>
            <dt>모델 대기</dt>
            <dd>
              {sec(r.model_s)} · {r.turns.length}회 호출
            </dd>
            {r.skill_s != null && (
              <>
                <dt>집기 예측</dt>
                <dd>{sec(r.skill_s)}</dd>
              </>
            )}
            <dt>로봇 동작</dt>
            <dd>{ready ? sec(r.motion_s) : '—'}</dd>
            <dt>전체 영상</dt>
            <dd>{ready ? sec(r.full_s) : '—'}</dd>
            {r.assessment && (
              <>
                <dt>모델 판단</dt>
                <dd>{assessments[r.assessment] || r.assessment}</dd>
              </>
            )}
          </dl>
          <AmpProgress trial={r} />
        </div>
        <section css={scrollChat} aria-label="턴별 대화와 입출력">
          <TurnNavigation turns={r.turns} expanded={expanded} select={select} />
          <div className="scroll-chat">
            <Thread
              r={r}
              select={select}
              expanded={expanded}
              seek={ready ? seek : undefined}
              motion={kind === 'motion'}
              time={ready ? time : undefined}
            />
          </div>
        </section>
      </div>
    </>
  )
}
