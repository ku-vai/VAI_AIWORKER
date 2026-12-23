import { css } from '@emotion/react'
import { Square } from 'lucide-react'
import { phase, surfaceLimits, title, useLab } from '../../shared'

export function Safety() {
  const { s } = useLab()
  return (
    <div className="stack">
      <p>
        SG2 제어 좌표계에서 양쪽 손목의 한 점씩 검사합니다. +X는 전방, +Y는 왼쪽, +Z는 위입니다. 표시되지
        않은 방향에는 손목 경계가 없습니다. 손목 검사만으로는 손가락과 작업대의 접촉을 감지할 수
        없습니다.
      </p>
      {Object.entries(s.wrist_bounds_mm ?? {}).map(([hand, axes]) => (
        <div className="box" key={hand}>
          <b>{hand === 'left' ? '왼쪽' : '오른쪽'} 손목</b>
          <p>
            {Object.entries(axes)
              .map(
                ([axis, [low, high]]) =>
                  (low != null ? `${low} ≤ ` : '') +
                  axis.toUpperCase() +
                  (high != null ? ` ≤ ${high}` : ''),
              )
              .join('　')}{' '}
            mm
          </p>
        </div>
      ))}
      {s.mode === 'real' && s.sg2_table && (
        <div className="box">
          <b>실물 정책과 일반 Bringup · {surfaceLimits(s.sg2_table)}</b>
          <p>
            상판 Z {s.sg2_table.top_mm} mm · 기본 여유 {s.sg2_table.clearance_mm} mm ·{' '}
            {s.sg2_table.frame}
          </p>
          {s.sg2_table.fingertip_clearance_mm != null && (
            <p>
              양쪽 그리퍼의 손끝 네 곳에는 추가 여유 {s.sg2_table.fingertip_clearance_mm} mm를
              적용합니다. 미리보기와 실행에 같은 기준을 사용합니다.
            </p>
          )}
          <p>
            실물 정책과 일반 복귀는 수평면을 기준으로 양팔과 그리퍼의 모형을 검사합니다. 실제 접촉, 상판
            기울기, 정지거리는 감지하지 못합니다. 설치가 바뀌면 높이를 다시 확인하세요.
          </p>
        </div>
      )}
      {s.mode === 'real' && s.scene === 'arm' && (
        <p>
          수동 Reset과 접힌 상태에서의 Bringup은 같은 경로를 반대 방향으로 따라갑니다. 지정 구간에서만
          측면과 하한을 벗어날 수 있으며 책상과 양팔의 충돌 검사는 유지됩니다.
        </p>
      )}
    </div>
  )
}

const controls = css({
  position: 'sticky',
  top: 0,
  zIndex: 50,
  color: '#fff',
  background: '#321b26',
  padding: '10px 0',
  boxShadow: '0 3px 12px #27091936',
  '& .row': { flexWrap: 'nowrap', gap: 10 },
  '& small': { display: 'block', color: '#ffdae0', marginTop: 4, lineHeight: 1.5 },
  '& button': {
    flexShrink: 0,
    color: 'white',
    fontSize: 17,
    fontWeight: 750,
    background: '#c31632',
    padding: '12px 22px',
    border: '2px solid #ff889a',
    minHeight: 52,
    '&:hover, &:focus-visible': { background: '#a30f29', borderColor: 'white' },
  },
  '& kbd': { marginLeft: 8, fontSize: 12, fontWeight: 500 },
  '& .resume': {
    color: '#291726',
    background: '#fff',
    borderColor: '#fff',
    fontSize: 14,
    padding: '8px 14px',
    minHeight: 38,
    marginTop: 6,
    '&:hover, &:focus-visible': { background: '#ffdae0' },
  },
  '@media(max-width: 580px)': {
    '& kbd': { display: 'none' },
    '& button': { padding: '10px 12px', fontSize: 15 },
    '& b': { fontSize: 13 },
  },
})

type Props = { stop: () => void; stopping: boolean; failed: boolean; resume?: () => void }
export function RealControls({ stop, stopping, failed, resume }: Props) {
  const {
    s: { live },
    presets,
    offline,
  } = useLab()
  const waiting = live.phase === 'awaiting_focus'
  const operation = live.operation === 'reset' ? 'Reset · worker_shutdown 접기' : 'Bringup 자세 복귀'
  return (
    <section css={controls} aria-label="실물 제어">
      <div className="wrap row">
        <div role="status">
          <b>
            실물 · {live.operation ? operation : title(presets[live.preset ?? ''])} ·{' '}
            {phase[live.phase ?? 'starting']}
            {live.stage && ` · ${live.stage}`}
          </b>
          <small>
            {failed || offline
              ? '정지 여부를 확인할 수 없습니다. 현장에서 물리 E-stop을 사용하세요.'
              : stopping
                ? '정지 요청 중 · 로봇 상태를 직접 확인하세요.'
                : waiting
                  ? '다른 창을 사용하는 동안 동작이 준비됐습니다. 시작한 창에서 주변을 확인한 후 계속하세요.'
                  : '현재 탭을 활성 상태로 유지하세요. 웹 정지는 통신에 의존합니다.'}
          </small>
          {waiting && resume && (
            <button
              type="button"
              className="resume"
              id="resume-real"
              disabled={offline || stopping || failed}
              onClick={resume}
            >
              실물 실행 계속
            </button>
          )}
        </div>
        <button type="button" id="stop-real" onClick={stop} aria-keyshortcuts="Escape">
          <Square fill="currentColor" />
          실물 정지 <kbd>Esc</kbd>
        </button>
      </div>
    </section>
  )
}
