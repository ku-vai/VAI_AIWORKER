import JSONFormatter from 'json-formatter-js'
import { Copy } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { Tabs } from '../../shared'
import { jsonPane } from './json.styles'

type View = { id: string; title: string; value?: string }
export function JsonPane({
  label,
  views,
  initial = 'json',
}: {
  label: string
  views: View[]
  initial?: 'json' | 'raw'
}) {
  const [mode, choose] = useState<string>(initial),
    [copied, copy] = useState('')
  const view = views.find((v) => v.id === mode && v.value) || views[0]
  const text = view.value
  const host = useRef<HTMLDivElement>(null)
  const fmt = useRef<JSONFormatter | null>(null)
  const [tree, show] = useState(false)
  const raw = view.id === 'raw'
  useEffect(() => {
    const node = host.current
    if (!node) return
    fmt.current = null
    node.replaceChildren()
    if (text != null && !raw) {
      try {
        const f = new JSONFormatter(JSON.parse(text), 1, {
          animateOpen: false,
          animateClose: false,
          useToJSON: false,
        })
        node.append(f.render())
        fmt.current = f
      } catch {
        /* Plain text also preserves incomplete model output. */
      }
    }
    show(!!fmt.current)
    node.scrollTop = 0
  }, [text, raw])
  async function clipboard() {
    try {
      await navigator.clipboard.writeText(text || '')
      copy('복사됨')
    } catch {
      copy('복사 실패')
    }
    setTimeout(() => copy(''), 1300)
  }
  return (
    <section css={jsonPane} className="json-pane">
      <div className="row">
        <b>{label}</b>
        <button type="button" className="link" disabled={!text} onClick={clipboard}>
          <Copy />
          {copied || '복사'}
        </button>
      </div>
      <Tabs
        label={`${label} 표시`}
        items={views.filter((v, i) => i === 0 || v.value).map((v) => [v.id, v.title])}
        value={view.id}
        onChange={choose}
      />
      <div className="tree-links">
        {tree &&
          [Infinity, 1].map((level) => (
            <button
              className="link"
              type="button"
              key={level}
              onClick={() => fmt.current?.openAtDepth(level)}
            >
              {level === 1 ? '전체 접기' : '전체 펼치기'}
            </button>
          ))}
      </div>
      <div className="json-view" hidden={!tree} ref={host} />
      {!tree && <pre className="json-view">{text ?? '저장된 응답이 없습니다.'}</pre>}
    </section>
  )
}
