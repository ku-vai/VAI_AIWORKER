import { useState } from 'react'
import { resultFilters } from './compare.styles'
import type { ComparisonProps } from './trials'
import { VideoComparison } from './VideoComparison'

export function VideoPages({ rows, varied, paired }: ComparisonProps & { paired?: boolean }) {
  const size = paired ? 2 : 6
  const [seed, choose] = useState('')
  const [page, setPage] = useState(0)
  const seeds = [...new Set(rows.flatMap((r) => (r.seed == null ? [] : [r.seed])))].sort((a, b) => a - b)
  const filtered = seed ? rows.filter((r) => String(r.seed) === seed) : rows
  const offset = page * size
  const visible = filtered.slice(offset, offset + size)
  return (
    <>
      {(rows.length > size || seeds.length > 1) && (
        <div css={resultFilters} className="inline">
          <b>영상 비교</b>
          {seeds.length > 1 && (
            <select
              value={seed}
              aria-label="영상 시드 필터"
              onChange={(e) => {
                choose(e.target.value)
                setPage(0)
              }}
            >
              <option value="">전체 시드</option>
              {seeds.map((v) => (
                <option key={v} value={v}>
                  시드 {v}
                </option>
              ))}
            </select>
          )}
          {filtered.length > size && (
            <>
              <button type="button" disabled={!page} onClick={() => setPage(page - 1)}>
                이전
              </button>
              <small>
                {paired
                  ? `${page + 1} / ${filtered.length / 2}쌍`
                  : `${offset + 1}–${offset + visible.length} / ${filtered.length}`}
              </small>
              <button
                type="button"
                disabled={offset + size >= filtered.length}
                onClick={() => setPage(page + 1)}
              >
                다음
              </button>
            </>
          )}
        </div>
      )}
      <VideoComparison key={visible.map((r) => r.id).join()} rows={visible} varied={varied} />
    </>
  )
}
