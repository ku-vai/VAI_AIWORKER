import { ArrowRight } from 'lucide-react'
import { useState } from 'react'
import { Empty, environment, taskName, title, useLab, when } from '../../shared'
import type { Trial } from '../../types'
import { Plans } from '../tabletop/Plans'
import { comparisonHead, resultFilters } from './compare.styles'
import { Paired } from './Paired'
import { Stats } from './Stats'
import { groupTrials } from './trials'

export function Compare({ sharedGroup }: { sharedGroup?: string }) {
  const { records, picked, group, setGroup, go } = useLab()
  const batches = groupTrials(records, (r) => r.group)
  const groups = [...batches].filter(([, rows]) => rows.length > 1)
  const manual = picked.map((k) => records.find((r) => r.id === k)).filter((r) => r !== undefined)
  if (sharedGroup && !batches.has(sharedGroup))
    return (
      <Empty>
        <p>이 비교 기록을 찾을 수 없습니다.</p>
        <button type="button" onClick={() => go('compare')}>
          비교 목록 열기
        </button>
      </Empty>
    )
  const id =
    sharedGroup && batches.has(sharedGroup)
      ? sharedGroup
      : group === 'manual' && manual.length > 1
        ? 'manual'
        : batches.has(group)
          ? group
          : groups[0]?.[0] || (manual.length > 1 ? 'manual' : '')
  const rows = id === 'manual' ? manual : [...(batches.get(id) ?? [])].reverse()
  const varied = new Set(rows.map((r) => r.instruction)).size > 1
  return (
    <>
      <div className="row page-head">
        <h1>결과 비교</h1>
        <button type="button" onClick={() => go('gallery')}>
          기록에서 선택
          <ArrowRight />
        </button>
      </div>
      {id ? (
        <>
          <div css={comparisonHead} className="row comparison-head">
            <h2>{varied ? `여러 과제 및 지시 · ${rows.length}회 실행` : rows[0]?.instruction}</h2>
            <select
              value={id}
              onChange={(e) => {
                setGroup(e.target.value)
                go(e.target.value === 'manual' ? 'compare' : `compare-${e.target.value}`)
              }}
              aria-label="비교할 실행 묶음"
            >
              {manual.length > 1 && <option value="manual">직접 선택한 실행 {manual.length}개</option>}
              {[...batches]
                .filter(([key, rows]) => rows.length > 1 || key === id)
                .map(([key, list]) => (
                  <option key={key} value={key}>
                    {list[0].example && 'SIM 예시 · '}
                    {when(list[0].created)} · {list.length}회 · {list[0].instruction.slice(0, 36)}
                  </option>
                ))}
            </select>
          </div>
          {id !== 'manual' && rows[0]?.scene === 'tabletop' && rows[0]?.total === rows.length && (
            <div className="row" style={{ flexWrap: 'wrap', gap: 10, marginBottom: 16 }}>
              <Plans group={id} />
              <a className="accent" href={`#compare-${id}`}>
                이 비교의 고정 링크
              </a>
            </div>
          )}
          <Results key={id} trials={rows} />
        </>
      ) : (
        <Empty>
          <p>비교 실험을 실행하거나 실행 기록에서 두 개 이상의 영상을 선택하세요.</p>
          <button type="button" className="primary" onClick={() => go('batch')}>
            비교 실험으로 이동
            <ArrowRight />
          </button>
        </Empty>
      )}
    </>
  )
}

const policyOf = (r: Trial) => r.preset ?? 'manual'
const taskOf = (r: Trial) => r.task ?? environment(r)

function Results({ trials }: { trials: Trial[] }) {
  const { presets } = useLab()
  const [task, chooseTask] = useState('')
  const [policy, choosePolicy] = useState('')
  const tasks = [...new Set(trials.map(taskOf))]
  const cases = trials.filter((r) => !task || taskOf(r) === task)
  const policies = [...new Set(cases.map(policyOf))]
  const rows = cases.filter((r) => !policy || policyOf(r) === policy)
  const varied = new Set(rows.map((r) => r.instruction)).size > 1
  return (
    <>
      {(tasks.length > 1 || policies.length > 1) && (
        <div css={resultFilters} className="inline">
          {tasks.length > 1 && (
            <select
              aria-label="결과 과제 필터"
              value={task}
              onChange={(e) => {
                chooseTask(e.target.value)
                if (
                  !trials.some(
                    (r) => (!e.target.value || taskOf(r) === e.target.value) && policyOf(r) === policy,
                  )
                )
                  choosePolicy('')
              }}
            >
              <option value="">모든 과제 ({tasks.length})</option>
              {tasks.map((id) => (
                <option key={id} value={id}>
                  {taskName(id)}
                </option>
              ))}
            </select>
          )}
          {policies.length > 1 && (
            <select
              aria-label="결과 정책 필터"
              value={policy}
              onChange={(e) => choosePolicy(e.target.value)}
            >
              <option value="">모든 정책 ({policies.length})</option>
              {policies.map((id) => (
                <option key={id} value={id}>
                  {title(presets[id], id)}
                </option>
              ))}
            </select>
          )}
          <span className="muted">
            {rows.length} / {trials.length}회
          </span>
        </div>
      )}
      {rows.some((r) => r.seed_count) ? (
        <p className="muted">
          같은 과제와 설정의 여러 배치를 묶어 집계합니다. 아래에서 시드별 영상을 비교할 수 있습니다.
        </p>
      ) : (
        varied && <p className="muted">지시와 과제, 시드가 같은 실행끼리 집계합니다.</p>
      )}
      <Stats rows={rows} varied={varied} />
      <Paired key={JSON.stringify([task, policy])} rows={rows} varied={varied} />
    </>
  )
}
