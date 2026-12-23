import { memo, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { cameraLabel, media } from '../../shared'
import type { Turn } from '../../types'
import { captures, previewBox } from './observation.styles'
import { ToolCalls } from './ToolCalls'

const camera: Record<string, string> = { left: '좌측', right: '우측', wrist: '손목' }

export function Attachments({
  id,
  images,
  views,
  step,
  preview,
}: {
  id: string
  images: string[]
  views?: string[]
  step?: number
  preview?: boolean
}) {
  const grid = useRef<HTMLDivElement>(null)
  useLayoutEffect(() => {
    const el = grid.current
    if (el && preview && images.length > 3) el.scrollTop = el.scrollHeight
  }, [preview, images.length])
  return (
    <div
      ref={grid}
      css={captures}
      className={images.length === 1 ? 'captures single' : 'captures'}
      data-preview={preview}
      data-count={images.length}
      data-multiview={!!views?.length}
    >
      {images.map((name, i) => {
        const match = name.match(/^policy-(\d+)-(\w+)\.jpg$/)
        const previous = match && step != null && +match[1] < step
        const label = match
          ? `${previous ? '이전 ' : ''}${match[1]}스텝 ${camera[match[2]]}`
          : views?.[i]
            ? cameraLabel(views[i])
            : '관측 이미지'
        const order = i + 1
        const url = media({ id }, name)
        return (
          <a
            href={url}
            key={`${name}-${order}`}
            target="_blank"
            rel="noreferrer"
            title={`첨부 ${order} · ${label} · ${name}`}
          >
            <img loading="lazy" alt={label} src={url} />
            <span>{label} ↗</span>
          </a>
        )
      })}
    </div>
  )
}

type Preview = {
  turn: Turn & { images: string[]; executed_count?: number }
  earlier_images?: number
  thread?: { earlier_images: number }
}

/** Only fetch the attachment and tool index when a turn is in or near the visible chat. */
export const ObservationPreview = memo(function ObservationPreview({
  id,
  number,
  stage,
}: {
  id: string
  number: number
  stage: string
}) {
  const host = useRef<HTMLDivElement>(null)
  const [info, load] = useState<Preview>()
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    const el = host.current
    if (!el) return
    const controller = new AbortController()
    const observer = new IntersectionObserver(
      (entries) => {
        if (!entries.some((entry) => entry.isIntersecting)) return
        observer.disconnect()
        fetch(`/api/trials/${id}/turns/${number}?view=chat&stage=${stage}`, {
          signal: controller.signal,
        })
          .then((res) => {
            if (!res.ok) throw new Error()
            return res.json() as Promise<Preview>
          })
          .then(({ turn, earlier_images, thread }) => {
            if (!controller.signal.aborted) {
              setFailed(false)
              load({
                turn,
                earlier_images: earlier_images ?? thread?.earlier_images,
              })
            }
          })
          .catch(() => {
            if (!controller.signal.aborted) setFailed(true)
          })
      },
      { rootMargin: '300px' },
    )
    observer.observe(el)
    return () => {
      observer.disconnect()
      controller.abort()
    }
  }, [id, number, stage])
  const images = info?.turn.images ?? []
  const previous = info?.earlier_images
  return (
    <div ref={host} css={previewBox} className="observation-preview">
      <small>
        {failed
          ? '첨부 이미지를 확인할 수 없습니다.'
          : !info
            ? '입력 이미지 확인 중…'
            : images.length
              ? `입력 이미지 ${images.length}장`
              : info.turn.tool_calls?.some((c) => c.name === 'python')
                ? '이번 모델 입력은 텍스트만 포함'
                : '이번 호출에 첨부한 이미지 없음'}
        {!!previous && ` · 이전 Codex 대화에 ${previous}장`}
      </small>
      {images.length > 0 && (
        <Attachments
          id={id}
          images={images}
          views={info?.turn.image_views}
          step={info?.turn.control_step}
          preview
        />
      )}
      {info && <ToolCalls id={id} turn={info.turn} />}
    </div>
  )
})
