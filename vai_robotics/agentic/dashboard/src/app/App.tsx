import {
  BookOpen,
  ChartNoAxesCombined,
  FlaskConical,
  History,
  Layers,
  type LucideIcon,
  WifiOff,
  X,
} from 'lucide-react'
import { Compare } from '../features/compare'
import { Gallery } from '../features/gallery'
import { Library, Native } from '../features/library'
import { Review } from '../features/review'
import { RealControls, Session, Workbench } from '../features/workbench'
import { AmpProgress, Lab, Logo, phase, taskName, title } from '../shared'
import { useRoute } from './useRoute'
import { useServer } from './useServer'

const pages: [string, string, LucideIcon][] = [
  ['lab', '실험실', FlaskConical],
  ['batch', '비교 실험', Layers],
  ['library', '연구 라이브러리', BookOpen],
  ['gallery', '실행 기록', History],
  ['compare', '결과 비교', ChartNoAxesCombined],
]

export function App() {
  const server = useServer()
  const {
    s,
    catalog: source,
    records,
    post,
    error,
    setError,
    offline,
    dialog,
    setDialog,
    stop: stopReal,
    stopping,
    stopFailed,
  } = server
  const { route, page, go, detail, sharedGroup, openReview, closeReview } = useRoute()
  const live = s?.live
  if (!s || !source || !live)
    return (
      <div className="loading">
        <Logo />
        {offline ? 'Agentic 서버에 다시 연결하는 중…' : '실험실 불러오는 중…'}
      </div>
    )
  const real = s.mode === 'real',
    robolab = s.scene === 'robolab',
    tabletop = s.scene === 'tabletop',
    supervising = real && s.busy
  const catalog = {
    ...source,
    presets: real
      ? source.arm_presets
      : robolab
        ? source.droid_presets
        : tabletop
          ? source.tabletop_presets
          : source.presets,
  }
  catalog.studies = source.studies.filter((st) => catalog.presets.some((p) => p.study === st.id))
  const presets = Object.fromEntries([...source.presets, ...catalog.presets].map((p) => [p.id, p]))
  const active = detail && records.find((r) => r.id === detail[1])
  const ctx = { ...server, s, catalog, presets, go, openReview }
  const tab = supervising ? 'lab' : page
  const stop = () => post('control', { group: live.group, action: 'stop' })
  const running = s.busy && !real && (
    <div className="row running" role="status">
      <span>
        <span className="inline">
          <i className="dot" />
          {live.number ?? 1} / {live.total ?? 1} · {s.task && `${taskName(live.task ?? s.task)} · `}
          {title(presets[live.preset ?? ''])} · {phase[live.phase || 'starting']}
        </span>
        {robolab && presets[live.preset ?? '']?.policy === 'amp1' && <AmpProgress live={live} />}
      </span>
      <button type="button" onClick={stop} className="stop">
        실험 중지
      </button>
    </div>
  )
  return (
    <Lab.Provider value={ctx}>
      {supervising && (
        <RealControls stop={stopReal} stopping={stopping} failed={stopFailed} resume={server.resume} />
      )}
      <header className="top">
        <div className="wrap row">
          <a href="#lab" className="brand">
            <Logo />
            agentic
          </a>
          <nav>
            {pages.map(([id, label, I]) => (
              <a key={id} href={`#${id}`} aria-current={tab === id ? 'page' : undefined}>
                <I />
                {label}
              </a>
            ))}
          </nav>
          <div className="inline server" role="status">
            {offline ? (
              <>
                <WifiOff />
                서버 연결 끊김
              </>
            ) : (
              <>
                <i className="dot" />
                {s.encoding_count > 0 ? `영상 ${s.encoding_count}개 저장 중` : '서버 연결됨'}
              </>
            )}
            <span className="divider" />
            <b className={real ? 'red' : ''}>
              {real ? 'REAL' : 'SIM'} · {robolab ? 'DROID' : tabletop ? 'UR5e' : 'FFW-SG2'}
            </b>
          </div>
        </div>
      </header>
      <main className="wrap">
        {(error || s.error || (!robolab && !tabletop && !s.wrist_bounds_mm)) && (
          <div role="alert" className="notice danger row">
            {error || s.error || 'Safety Box 상태를 확인할 수 없습니다. 실행을 차단했습니다.'}
            {error && (
              <button
                type="button"
                className="plain icon"
                aria-label="닫기"
                onClick={() => setError('')}
              >
                <X />
              </button>
            )}
          </div>
        )}
        {['gallery', 'compare', 'library'].includes(tab) && running}
        {tab === 'gallery' ? (
          <Gallery />
        ) : tab === 'compare' ? (
          <Compare sharedGroup={sharedGroup} />
        ) : tab === 'library' ? (
          <Library route={route} />
        ) : (
          <Workbench batch={tab === 'batch'} running={running} />
        )}
      </main>
      {(dialog === 'session' || dialog === 'robolab') && !s.busy && (
        <Session robolab={dialog === 'robolab'} close={() => setDialog('')} />
      )}
      {!supervising && (dialog === 'apple' || dialog === 'astranomy') && (
        <Native key={dialog} source={dialog} close={() => setDialog('')} />
      )}
      {active && !supervising && (
        <Review key={active.id} r={active} turn={Number(detail[2] ?? 1)} close={closeReview} />
      )}
    </Lab.Provider>
  )
}
