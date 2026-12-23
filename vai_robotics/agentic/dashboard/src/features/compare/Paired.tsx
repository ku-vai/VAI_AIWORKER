import { useState } from 'react'
import { modelName, title, useLab } from '../../shared'
import { display, summary } from '../profiles/values'
import { pairedPanel } from './compare.styles'
import { type Outcome, type Pair, pairGroups } from './pairs'
import type { ComparisonProps } from './trials'
import { VideoPages } from './VideoPages'

const outcomes: [Outcome, string][] = [
  ['base', '기준만 성공'],
  ['variant', '변경만 성공'],
  ['both', '둘 다 성공'],
  ['neither', '둘 다 실패'],
  ['unrated', '미판정'],
]
function differs(pair: Pair) {
  return pair.outcome === 'base' || pair.outcome === 'variant'
}

export function Paired(props: ComparisonProps) {
  const { catalog } = useLab()
  const [selection, choose] = useState('')
  const [filter, show] = useState('all')
  const groups = pairGroups(props.rows)
  const key = groups.has(selection) ? selection : [...groups.keys()][0]
  const pairs = groups.get(key)
  if (!pairs) return <VideoPages {...props} />
  const { base, variant } = pairs[0]
  const presets = base.scene === 'tabletop' ? catalog.tabletop_presets : catalog.droid_presets
  const find = (r: Pair['variant']) => presets.find((p) => p.id === r.preset)
  const p = find(variant)
  const cfg = variant.configuration
  const counts = outcomes.map(([id, label]) => ({
    id,
    label,
    n: pairs.filter((pair) => pair.outcome === id).length,
  }))
  const different = pairs.filter(differs)
  const selected =
    filter === 'matched'
      ? pairs
      : filter === 'different'
        ? different
        : pairs.filter((pair) => pair.outcome === filter)
  const videos = selected.flatMap(({ base, variant }) => [base, variant])
  return (
    <>
      <section css={pairedPanel} className="panel padded" aria-label="기준과 변경 결과">
        <div className="row">
          <h2>기준과 변경 결과 · {pairs.length}쌍</h2>
          {groups.size > 1 ? (
            <select
              aria-label="변경 조건 선택"
              value={key}
              onChange={(e) => {
                choose(e.target.value)
                show('all')
              }}
            >
              {[...groups].map(([id, [{ variant: r }]]) => (
                <option key={id} value={id}>
                  {title(find(r))} · {modelName(r.model)} · {summary(find(r), r.configuration.changes)}
                </option>
              ))}
            </select>
          ) : (
            <b>
              {title(p)} · {modelName(base.model)}
            </b>
          )}
        </div>
        <div className="changes">
          {Object.keys(cfg.changes).map((k) => (
            <span key={k}>
              <b>{p?.controls?.[k]?.label ?? k}</b> {display(p?.controls?.[k], cfg.baseline[k])} →{' '}
              {display(p?.controls?.[k], cfg.changes[k])}
            </span>
          ))}
        </div>
        <div className="row">
          <div className="counts">
            {counts
              .filter(({ id, n }) => id !== 'unrated' || n > 0)
              .map(({ id, label, n }) => (
                <span key={id}>
                  {label} <b>{n}</b>
                </span>
              ))}
          </div>
          <select
            aria-label="쌍별 영상 필터"
            value={videos.length ? filter : 'all'}
            onChange={(e) => show(e.target.value)}
          >
            <option value="all">전체 영상</option>
            <option value="matched">기준과 변경만 · {pairs.length}쌍</option>
            <option disabled={!different.length} value="different">
              결과가 다른 쌍만 · {different.length}쌍
            </option>
            {counts
              .filter(({ n }) => n)
              .map(({ id, label, n }) => (
                <option key={id} value={id}>
                  {label} · {n}쌍
                </option>
              ))}
          </select>
        </div>
        <small>
          과제, 지시, 모델, 시드와 반복 번호가 같은 실행을 짝지었습니다. 같은 조건에서도 모델의 응답은
          달라질 수 있습니다.
        </small>
      </section>
      {videos.length ? (
        <VideoPages key={key + filter} rows={videos} varied={props.varied} paired />
      ) : (
        <VideoPages {...props} />
      )}
    </>
  )
}
