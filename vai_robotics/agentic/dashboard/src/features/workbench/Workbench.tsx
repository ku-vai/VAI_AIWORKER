import { ArrowRight, ChevronRight, Layers, MessageSquareText, Plus } from 'lucide-react'
import { type ReactNode, useEffect, useLayoutEffect, useState } from 'react'
import { Empty, useLab } from '../../shared'
import { Cards } from '../gallery'
import { CameraView } from './CameraView'
import { Instruction } from './Instruction'
import { SessionChat } from './SessionChat'
import { Setup } from './Setup'
import { batchLink, workspace } from './workbench.styles'

export function Workbench({ batch, running }: { batch: boolean; running: ReactNode }) {
  const { s, records, go, setDialog, setGroup, setPicked } = useLab()
  const [chat, setChat] = useState('')
  const { live } = s
  const current = records.filter((r) => r.session === s.session)
  const runningTrial = s.busy && !live.operation
  const showChat = s.busy ? runningTrial : !batch && chat === s.session && current.length > 0
  useEffect(() => {
    if (runningTrial) setChat(batch ? '' : s.session)
  }, [runningTrial, s.session, batch])
  useLayoutEffect(() => {
    if (showChat && window.innerWidth > 800) window.scrollTo(0, 0)
  }, [showChat])
  const groupId = live.group
  const groupSize = groupId ? records.filter((r) => r.group === groupId).length : 0
  if (batch && s.mode === 'real')
    return (
      <Empty>
        <p>비교 실험은 시뮬레이션에서만 실행할 수 있습니다.</p>
        <button type="button" onClick={() => setDialog('session')}>
          새 세션 설정
        </button>
      </Empty>
    )
  const heading = (
    <div className="row page-head">
      <div className="inline heading">
        <h1>{batch ? '비교 실험' : '실험실'}</h1>
        {!batch && <span className="session optional">세션 {s.session.slice(0, 8)}</span>}
      </div>
      <div className="inline">
        {batch && !s.busy && (
          <a href="#library" className="button">
            연구 라이브러리
            <ChevronRight />
          </a>
        )}
        {!batch && !!current.length && !s.busy && !showChat && (
          <button
            type="button"
            title="세션 대화"
            className="plain"
            onClick={() => setChat(s.session)}
            disabled={s.busy}
          >
            <MessageSquareText />
            <span className="optional">세션 대화</span>
          </button>
        )}
        <button type="button" onClick={() => setDialog('session')} disabled={s.busy}>
          <Plus />새 세션
        </button>
      </div>
    </div>
  )
  return (
    <>
      {!showChat && heading}
      <div
        css={workspace}
        className="workspace"
        data-chat={showChat}
        data-supervising={s.mode === 'real' && s.busy}
      >
        <div className="scene-column">
          {showChat && heading}
          {running}
          <CameraView key={s.scene} />
          {!s.busy && <Instruction batch={batch} edit={() => setChat('')} />}
        </div>
        {showChat ? (
          <SessionChat key={s.session} records={current} close={() => setChat('')} />
        ) : (
          <Setup key={`${s.session}/${batch}`} batch={batch} />
        )}
      </div>
      {batch && !s.busy && groupId && groupSize > 1 && (
        <button
          type="button"
          css={batchLink}
          className="batch-link row"
          onClick={() => {
            setGroup(groupId)
            setPicked([])
            go('compare')
          }}
        >
          <span className="inline">
            <Layers />
            이번 실험 {groupSize}개 결과 비교
          </span>
          <ArrowRight />
        </button>
      )}
      <div className="row subheading">
        <h2>최근 실행</h2>
        <a href="#gallery" className="link">
          전체 보기
          <ChevronRight />
        </a>
      </div>
      <Cards records={records.slice(0, 4)} compact />
    </>
  )
}
