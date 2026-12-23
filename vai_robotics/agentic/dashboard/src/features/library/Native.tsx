import { ArrowUpRight, Download } from 'lucide-react'
import { Fragment, useEffect, useState } from 'react'
import { api, Modal, modelName } from '../../shared'
import type { Field, NativeCatalog } from './nativeCatalog'
import { nativeJob } from './nativeJob'

type NativeSource = 'apple' | 'astranomy'
type NativeProps = { source: NativeSource; close: () => void }

export function Native({ source, close }: NativeProps) {
  const [data, setData] = useState<NativeCatalog | null>(null)
  const [err, setErr] = useState('')
  const [id, setId] = useState('')
  const [task, setTask] = useState(source === 'apple' ? 'BananaInBowlTask' : 'YogurtInBowlTask')
  useEffect(() => {
    let active = true
    api<NativeCatalog>(source)
      .then((result) => {
        if (active) setData(result)
      })
      .catch((e: unknown) => {
        if (active) setErr(e instanceof Error ? e.message : '실험 목록을 불러오지 못했습니다.')
      })
    return () => {
      active = false
    }
  }, [source])
  const name = source === 'apple' ? 'Apple AMP1' : 'NVIDIA Astranomy'
  const selection = data && nativeJob(data, id, task)
  if (!data || !selection)
    return (
      <Modal title={name} close={close}>
        {err || (data ? '등록된 실험이 없습니다.' : '불러오는 중…')}
      </Modal>
    )
  const { preset: p, description, job, runs, fields, note } = selection
  const info: Field[] = [['모델', `${modelName(p.model)} · ${p.effort}`], ...fields]
  return (
    <Modal
      title={`${name} · 원본`}
      close={close}
      footer={
        <>
          <b>총 {runs.toLocaleString('ko-KR')}회</b>
          <a href={`/api/${source}/${p.id}/${job}`} download className="button primary">
            <Download />
            스크립트 저장
          </a>
        </>
      }
    >
      <div className="stack">
        <div className="inline">
          <a className="link" href={data.report} target="_blank" rel="noreferrer">
            연구 원문
            <ArrowUpRight />
          </a>
          <a className="link" href={data.repository} target="_blank" rel="noreferrer">
            공개 코드
            <ArrowUpRight />
          </a>
        </div>
        <label>
          실험 설정
          <select
            value={p.id}
            onChange={(e) => {
              setId(e.target.value)
              if (e.target.value === 'agentic-demo' && ['full120', 'ablation30'].includes(task))
                setTask('YogurtInBowlTask')
            }}
          >
            {data.presets.map((x) => (
              <option key={x.id} value={x.id}>
                {x.label}
              </option>
            ))}
          </select>
        </label>
        {job !== 'default' && (
          <label>
            과제
            <select value={task} onChange={(e) => setTask(e.target.value)}>
              <optgroup label="과제 묶음" disabled={p.instruction === 'video'}>
                <option value="ablation30">NVIDIA 비교 실험 30개</option>
                <option value="full120">전체 120개</option>
              </optgroup>
              <optgroup label="개별 과제">
                {data.tasks.map((t) => (
                  <option key={t}>{t}</option>
                ))}
              </optgroup>
            </select>
          </label>
        )}
        {description && <p>{description}</p>}
        <dl>
          {info.map(([k, v]) => (
            <Fragment key={k}>
              <dt>{k}</dt>
              <dd>{v}</dd>
            </Fragment>
          ))}
        </dl>
        <p className="muted">
          {note} 스크립트 저장 시 모델을 호출하지 않습니다. 실행할 때 비용이 발생할 수 있습니다.
        </p>
      </div>
    </Modal>
  )
}
