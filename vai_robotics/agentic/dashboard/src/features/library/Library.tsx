import { ChevronRight, FileTerminal } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Tabs, toggle, useLab } from '../../shared'
import { library } from './library.styles'
import { SelectedSetups } from './SelectedSetups'
import { StudyList } from './StudyList'

export function Library({ route }: { route: string }) {
  const { s, catalog, setups, setSetups, setDialog, policy, setPolicy } = useLab()
  const [filter, filterBy] = useState('all')
  useEffect(() => {
    if (route === 'robolab') setDialog('robolab')
    if (route === 'astranomy' || route === 'apple') filterBy(route)
  }, [route, setDialog])
  const real = s.mode === 'real'
  const selected = real ? (policy === 'manual' ? [] : [policy]) : setups
  const tabletop = s.scene === 'tabletop'
  const droid = s.scene === 'robolab'
  const onToggle = (id: string) =>
    real ? setPolicy(id === policy ? 'manual' : id) : setSetups(toggle(selected, id))
  const tabs: [string, string][] = [['all', '전체']]
  for (const study of catalog.studies) tabs.push([study.id, study.label])
  return (
    <div css={library} className="library">
      <div className="row page-head">
        <h1>연구 라이브러리</h1>
      </div>
      <div className="library-body">
        <section className="panel padded">
          <div className="row">
            <h2>정책 프리셋</h2>
            <span className="muted">
              {tabletop
                ? 'UR5e · Tabletop'
                : real
                  ? 'FFW-SG2 · 실물'
                  : droid
                    ? 'DROID · 15 Hz'
                    : 'FFW-SG2 · 15 Hz'}
            </span>
          </div>
          <p>
            {real
              ? '실물에서 사용할 정책 하나를 선택하세요. 실험실에서 지시를 입력하고 실행합니다.'
              : '비교할 정책을 선택하세요. 과제와 시드는 실행 환경에서 지정합니다.'}
          </p>
          <Tabs items={tabs} value={filter} onChange={filterBy} label="연구 선택" />
          <StudyList references selected={selected} onToggle={onToggle} filter={filter} />
        </section>
        <aside className="stack">
          <SelectedSetups selected={selected} onToggle={onToggle} />
          <section className="panel padded stack">
            <h2>원본 벤치마크</h2>
            <p>
              공개 연구 저장소에서 실행할 Bash 스크립트를 만듭니다. 결과는 각 연구 폴더에 저장됩니다.
            </p>
            {catalog.studies.map((study) => {
              const source = study.id
              if (source !== 'apple' && source !== 'astranomy') return null
              return (
                <button type="button" key={source} className="row" onClick={() => setDialog(source)}>
                  <span className="inline">
                    <FileTerminal />
                    {study.label}
                  </span>
                  <ChevronRight />
                </button>
              )
            })}
          </section>
          <div className="explanation">
            <h3>{tabletop ? 'Tabletop' : droid ? 'DROID' : 'FFW-SG2'} 적용 방식</h3>
            <p>
              {tabletop
                ? '같은 시드에서 세 연구의 계획 방식을 비교합니다. 모든 동작은 UR5e의 접촉 기반 집기 제어기를 사용합니다.'
                : real
                  ? '실물에서는 세션에서 켠 관측을 사용합니다. Direct는 여러 동작을 한 번에, Agentic은 한 동작씩 요청합니다.'
                  : droid
                    ? 'Direct와 Agentic은 NVIDIA의 DROID 카메라 세 대와 말단 자세를 사용합니다. Direct는 관절각도 읽습니다.'
                    : 'Direct와 Agentic은 양팔 집게의 위치와 가상 카메라 세 대를 사용합니다.'}
            </p>
            <p>
              {droid
                ? 'AMP1은 Apple의 ml-amp 시스템 지침, Python 커널과 로봇 SDK를 사용합니다. 선택한 모델과 제공자에 따라 논문의 실행 조건과 다릅니다.'
                : 'AMP1은 텍스트로 시작하고 에이전트가 Python에서 관측을 요청합니다. show로 표시하거나 view_image로 다시 연 이미지만 모델에 전달합니다.'}
            </p>
            <p>추론 강도는 프리셋에 따라 달라집니다. 모델과 함께 결과에 기록됩니다.</p>
          </div>
        </aside>
      </div>
    </div>
  )
}
