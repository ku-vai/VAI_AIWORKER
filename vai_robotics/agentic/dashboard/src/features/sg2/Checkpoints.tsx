import { css } from '@emotion/react'
import { useState } from 'react'
import { PoseView } from './PoseView'
import type { Inspection } from './pose'

const parts = css({
  display: 'grid',
  gap: 10,
  minWidth: 0,
  fontSize: 13,
  '& .stages': { display: 'grid', gridTemplateColumns: 'repeat(5,1fr)', gap: 5 },
  '& .stages button': { padding: '7px 3px', fontSize: 12, minWidth: 0 },
  '& .stages button[aria-pressed="true"]': {
    background: 'var(--violet)',
    color: 'white',
    borderColor: 'transparent',
  },
  '& .reading': {
    display: 'flex',
    alignItems: 'baseline',
    justifyContent: 'space-between',
    gap: 6,
    flexWrap: 'wrap',
  },
  '& .bar': {
    display: 'grid',
    gap: 8,
    gridTemplateColumns: 'auto minmax(0,1fr)',
    alignItems: 'center',
    fontSize: 12,
  },
  '& input': { padding: 0, width: '100%', height: 18, accentColor: 'var(--violet)' },
  '& .phase': { minHeight: 66, lineHeight: 1.75 },
  '& .coords': {
    display: 'grid',
    gridTemplateColumns: '1fr 1fr 1fr 1fr',
    textAlign: 'right',
    fontVariantNumeric: 'tabular-nums',
    gap: 3,
  },
  '& .coords > :first-child': { textAlign: 'left' },
  '& .outside': { color: '#92480f', fontWeight: 600 },
})

export function Checkpoints({ data }: { data: Inspection }) {
  const path = [data.current, ...data.steps]
  const labels =
    data.route === 'unfold'
      ? ['현재', '1 전개', '2 펼침', '3 정렬', '4 복귀']
      : data.route === 'reset'
        ? ['현재', '1 정렬', '2 펼침', '3 접기', '4 최종']
        : ['현재', 'Bringup']
  const [value, setValue] = useState(path.length - 1)
  const start = Math.floor(value),
    end = Math.ceil(value)
  const q = path[start].q.map((v, i) => v + (path[end].q[i] - v) * (value - start))
  const label =
    start !== end
      ? '단계 사이 · 관절 보간'
      : start === 0
        ? '실측 스냅샷'
        : `${start}단계 · ${data.steps[start - 1].name}`
  const phase = data.fold.segments[end - 1]
  return (
    <div css={parts}>
      <PoseView names={data.joint_names} q={q} label={`미리보기 · ${label}`} />
      <label className="bar">
        경로 보기
        <input
          type="range"
          min={0}
          max={path.length - 1}
          step={0.01}
          value={value}
          onChange={(e) => setValue(e.target.valueAsNumber)}
        />
      </label>
      <div className="stages" css={{ gridTemplateColumns: `repeat(${labels.length}, 1fr)` }}>
        {labels.map((name, i) => (
          <button type="button" key={name} aria-pressed={value === i} onClick={() => setValue(i)}>
            {name}
          </button>
        ))}
      </div>
      <div className="box">
        <div className="coords muted">
          <span>손목 mm</span>
          <span>X</span>
          <span>Y</span>
          <span>Z</span>
        </div>
        {start === end ? (
          (['left', 'right'] as const).map((h) => {
            const side = path[start][h]
            return (
              <div className="coords" key={h}>
                <b>{h === 'left' ? '왼손' : '오른손'}</b>
                {['X', 'Y', 'Z'].map((axis, index) => (
                  <span
                    key={axis}
                    className={side.violations.some((v) => v.axis === axis) ? 'outside' : ''}
                  >
                    {side.wrist_mm[index].toFixed(1)}
                  </span>
                ))}
              </div>
            )
          })
        ) : (
          <div>단계 버튼을 누르면 해당 자세의 손목 좌표가 표시됩니다.</div>
        )}
        <small className="outside">갈색 숫자는 일반 작업용 Safety Box를 벗어나는 좌표입니다.</small>
      </div>
      {phase && (
        <div className="phase">
          <div className="reading">
            <b>
              {end}단계 · {phase.samples}개 자세 검사
            </b>
            <span>책상 보호 구역까지 최소 {phase.desk_gap_mm.toFixed(1)} mm</span>
          </div>
          <div className="reading">
            <span>손목 |Y| 최대 {phase.wrist_y_abs_max_mm.toFixed(1)} mm</span>
            <span>손목 Z 최소 {phase.wrist_z_min_mm.toFixed(1)} mm</span>
          </div>
        </div>
      )}
      <small className="muted">
        시작하면 경로를 다시 검사합니다. 동작 중에는 실물 정지 버튼 또는 Esc를 사용하세요.
      </small>
    </div>
  )
}
