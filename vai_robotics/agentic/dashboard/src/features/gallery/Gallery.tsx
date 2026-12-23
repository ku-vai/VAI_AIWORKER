import { ArrowRight, ChartNoAxesCombined, Download, Search } from 'lucide-react'
import { useState } from 'react'
import { modelName, setupName, taskName, useLab } from '../../shared'
import { Cards } from './Cards'
import { filters, galleryNote, moreButton, selectionBar } from './gallery.styles'

const pageSize = 12

export function Gallery() {
  const { records, s, presets, picked, setPicked, setGroup, go } = useLab()
  const [query, search] = useState('')
  const [model, choose] = useState('')
  const [condition, setCondition] = useState('')
  const [scope, setScope] = useState('')
  const [limit, setLimit] = useState(pageSize)
  const keyword = query.trim().toLowerCase()
  const list = records.filter(
    (r) =>
      (!scope ||
        (scope === 'current' && r.session === s.session) ||
        (scope === 'user' && !r.example) ||
        (scope === 'examples' && r.example)) &&
      [r.instruction, r.task, r.task && taskName(r.task)].join(' ').toLowerCase().includes(keyword) &&
      (!model || r.model === model) &&
      (!condition || condition === setupName(r, presets)),
  )
  const setups = new Set(records.map((r) => setupName(r, presets)))
  const models = new Set(records.map((r) => r.model))
  return (
    <>
      <div className="page-head row">
        <h1>
          실행 기록 <em>{list.length}</em>
        </h1>
        <a href="/api/results.csv" download className="button">
          <Download />
          전체 CSV
        </a>
      </div>
      <div css={filters} className="filters">
        <div className="search">
          <Search />
          <input
            aria-label="작업 지시 검색"
            type="search"
            placeholder="작업 지시 또는 과제 검색"
            value={query}
            onChange={(e) => search(e.target.value)}
          />
        </div>
        <select aria-label="세션 필터" value={scope} onChange={(e) => setScope(e.target.value)}>
          <option value="">전체 세션</option>
          <option value="current">현재 세션</option>
          {records.some((r) => r.example) && (
            <>
              <option value="user">검증 예시 제외</option>
              <option value="examples">SIM 검증 예시</option>
            </>
          )}
        </select>
        <select aria-label="설정 필터" value={condition} onChange={(e) => setCondition(e.target.value)}>
          <option value="">모든 설정</option>
          {[...setups].map((v) => (
            <option key={v}>{v}</option>
          ))}
        </select>
        <select aria-label="모델 필터" value={model} onChange={(e) => choose(e.target.value)}>
          <option value="">모든 모델</option>
          {[...models].map((v) => (
            <option key={v} value={v}>
              {modelName(v)}
            </option>
          ))}
        </select>
      </div>
      <div css={galleryNote} className="row gallery-note">
        <span className="muted">카드 왼쪽 위에서 최대 4개의 실행을 선택해 비교할 수 있습니다.</span>
        {picked.length > 0 && (
          <button type="button" className="link" onClick={() => setPicked([])}>
            선택 해제
          </button>
        )}
      </div>
      <Cards records={list.slice(0, limit)} />
      {list.length > limit && (
        <button
          type="button"
          css={moreButton}
          className="more"
          onClick={() => setLimit((n) => n + pageSize)}
        >
          더 보기
        </button>
      )}
      {picked.length > 0 && (
        <div css={selectionBar} className="selectionbar">
          <button
            type="button"
            className="primary"
            disabled={picked.length < 2}
            onClick={() => {
              setGroup('manual')
              go('compare')
            }}
          >
            <ChartNoAxesCombined />
            선택한 실행 비교 · {picked.length}개<ArrowRight />
          </button>
        </div>
      )}
    </>
  )
}
