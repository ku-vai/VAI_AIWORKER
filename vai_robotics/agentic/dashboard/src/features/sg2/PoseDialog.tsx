import { css } from '@emotion/react'
import { RefreshCw } from 'lucide-react'
import { useState } from 'react'
import { Modal, surfaceLimits, useLab } from '../../shared'
import { Checkpoints } from './Checkpoints'
import { type Inspection, useSnapshot } from './pose'

const review = css({
  display: 'grid',
  gridTemplateColumns: '1.25fr 1fr',
  gap: 22,
  alignItems: 'start',
  '& .details': { display: 'grid', gap: 12, fontSize: 13, minWidth: 0 },
  '& .review-box': {
    display: 'flex',
    alignItems: 'start',
    gap: 10,
    cursor: 'pointer',
    lineHeight: 1.65,
    fontWeight: 600,
  },
  '& .review-box input': {
    width: 17,
    height: 17,
    flexShrink: 0,
    marginTop: 2,
    accentColor: 'var(--violet)',
  },
  '& p': { margin: 0 },
  '& h3': { fontSize: 15 },
  '& .groups': { display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 },
  '& .groups div': { padding: 12, border: '1px solid var(--line)', borderRadius: 10 },
  '& .groups b': { display: 'block', fontSize: 18 },
  '& .groups small': { fontSize: 12, color: 'var(--gray)' },
  '@media(max-width:920px)': { gridTemplateColumns: '1fr', gap: 16 },
})

function problem(data: Inspection) {
  if (data.controlled) return '다른 제어기가 SG2를 사용 중입니다.'
  if (data.fold.error) return data.fold.error
  if (data.at_target)
    return data.route === 'reset'
      ? '이미 worker_shutdown의 접기 자세입니다.'
      : '이미 Bringup 자세입니다.'
  if (data.route !== 'bringup' && data.fold.segments.length !== 4)
    return '4개 구간의 검사를 완료하지 못했습니다.'
  return ''
}

function GuardInfo({ data }: { data: Inspection }) {
  const { s } = useLab()
  const { fold } = data
  if (data.route === 'bringup')
    return (
      <>
        <h3>작업 영역에서 Bringup으로 복귀</h3>
        {s.sg2_table && <b>{surfaceLimits(s.sg2_table)}</b>}
        <p>양팔과 리프트, 머리 기울기가 초기 자세로 돌아갑니다. 머리의 좌우 방향은 유지합니다.</p>
        <p className="warning">
          {s.sg2_table?.fingertip_clearance_mm === 0 &&
            '손끝의 추가 여유가 0 mm입니다. 실제 접촉 여부를 확인하세요. '}
          <strong>양쪽 그리퍼가 열립니다.</strong> 물체가 떨어질 수 있습니다. 경로에 사람이나 장애물이
          없는지 확인하세요.
        </p>
        <p>동작 중에는 이 탭을 켜 두세요. 물리 E-stop도 사용할 수 있어야 합니다.</p>
      </>
    )
  const unfold = data.route === 'unfold'
  const minDesk = Math.min(...fold.segments.map((s) => s.desk_gap_mm))
  const minArms = Math.min(...fold.segments.map((s) => s.arm_gap_mm))
  return (
    <>
      <h3>{unfold ? '접힌 양팔을 펼쳐 Bringup으로 복귀' : 'Reset 전용 경로 검사'}</h3>
      <p>
        {unfold
          ? 'Reset 경로를 역순으로 따라갑니다. shutdown3 → shutdown2 → shutdown1 → Bringup 순서로 이동합니다. 마지막에 리프트와 머리 기울기를 복귀시키고 머리 좌우 방향은 유지합니다.'
          : '그리퍼를 열면서 1 → 2 → 3 → 4 순으로 양팔을 접습니다. 머리와 리프트는 유지하며, 접은 뒤 멈춥니다. 전원과 inbound 연결은 유지됩니다.'}
      </p>
      {fold.segments.length === 4 && (
        <>
          <p>
            <b>
              손목이 로봇 중심에서 좌우로 최대{' '}
              {Math.ceil(Math.max(...fold.segments.map((s) => s.wrist_y_abs_max_mm)))} mm까지 벌어집니다.
            </b>{' '}
            손가락과 팔꿈치는 더 멀리 나갈 수 있습니다.
          </p>
          <div className="groups">
            <div>
              <small>책상 보호 구역과의 간격</small>
              <b>{minDesk.toFixed(1)} mm</b>
            </div>
            <div>
              <small>양팔 이동 공간 사이 간격</small>
              <b>{minArms.toFixed(1)} mm</b>
            </div>
          </div>
          <p className="muted">
            모형 기준 최소 간격입니다. 전 구간을 {fold.sample_deg}° 이하 간격으로 검사하며 양팔 사이{' '}
            {fold.clearance_mm} mm, 책상까지 {fold.desk_margin_mm} mm 미만이면 시작하지 않습니다. 실측
            거리나 정지거리를 보장하지 않습니다.
          </p>
        </>
      )}
      <div className="box">
        <b>책상 보호 구역 · sg2_control 좌표</b>
        <p>
          앞쪽 X ≥ {fold.near_x_mm} mm, 높이 Z ≤ {fold.top_z_mm} mm 영역 전체와 원본 작업대의 기둥을
          검사합니다. 실제 책상과 설치물이 이 가정과 다르면 실행하지 마세요.
        </p>
      </div>
      <p>
        손목은 이 경로의 지정 구간에서만 작업 영역 밖으로 나갑니다.{' '}
        {unfold
          ? '마지막 복귀 구간에는 일반 Safety Box를 적용합니다.'
          : '다시 펼칠 때는 Bringup 자세로 복귀를 선택하세요.'}
      </p>
    </>
  )
}

export function PoseDialog({
  close,
  blocked,
  operation,
}: {
  close: () => void
  blocked: boolean
  operation: 'reset' | 'bringup'
}) {
  const { s, post } = useLab()
  const { data, error, refresh } = useSnapshot(s.session, operation)
  const [reviewed, setReviewed] = useState(false)
  const issue = data ? problem(data) : error
  const reset = operation === 'reset'
  const wide = data?.route !== 'bringup'
  const disabled = blocked || !data || Boolean(issue) || (wide && !reviewed)
  function start() {
    if (disabled) return
    close()
    void post(operation, {
      session: s.session,
      real_execution: reset ? 'shutdown_pose' : wide ? 'unfold_from_shutdown' : 'bringup',
      ...(wide && { fixture_confirmed: reviewed }),
    })
  }
  return (
    <Modal
      title={reset ? 'Reset · worker_shutdown 접기 자세' : '실물 FFW-SG2 · Bringup 자세로 복귀'}
      close={close}
      size="wide"
      footer={
        <>
          <button type="button" onClick={close}>
            닫기
          </button>
          <button
            type="button"
            id={`start-${operation}`}
            className="primary"
            disabled={disabled}
            onClick={start}
          >
            {reset
              ? '실물 접기 시작'
              : data?.route === 'unfold'
                ? '실물 펼치기 및 복귀 시작'
                : '실물 복귀 시작'}
          </button>
        </>
      }
    >
      <div className="stack">
        <div className="row">
          <b role="status">
            {data
              ? '관절 스냅샷 · 실물 동작 없음'
              : error
                ? '관절값 확인 실패'
                : '현재 관절값으로 경로를 검사하는 중…'}
          </b>
          <button
            type="button"
            onClick={() => {
              setReviewed(false)
              refresh()
            }}
            disabled={blocked || (!data && !error)}
          >
            <RefreshCw /> 관절값 갱신
          </button>
        </div>
        {issue && (
          <div role="status" className={data?.at_target ? 'box' : 'warning'}>
            {issue}
          </div>
        )}
        {data && (
          <div css={review}>
            <Checkpoints data={data} />
            <div className="details">
              <GuardInfo data={data} />
              {wide && !issue && (
                <>
                  <p className="warning">
                    충돌 후 점검 전이거나 접촉·하중이 남아 있으면 실행하지 마세요. 카메라와 케이블 등
                    모형 외 돌출물도 확인하세요. 동작 범위 밖에서 이 탭을 유지하세요. 웹 정지는 통신에
                    의존합니다.
                  </p>
                  <label className="review-box">
                    <input
                      type="checkbox"
                      checked={reviewed}
                      onChange={(e) => setReviewed(e.target.checked)}
                    />
                    책상 위치와 높이, 양팔 끝까지의 여유 공간, 빈 그리퍼와 물리 E-stop을 현장에서
                    확인했습니다.
                  </label>
                </>
              )}
            </div>
          </div>
        )}
      </div>
    </Modal>
  )
}
