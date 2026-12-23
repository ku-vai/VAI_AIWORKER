import { useState } from 'react'
import type { Preset, Settings } from '../../types'
import { invalid } from './values'

type SavedProfile = { name: string; settings: Settings }

function read(key: string, p: Preset) {
  try {
    const list = JSON.parse(localStorage.getItem(key) ?? '[]') as SavedProfile[]
    return list.filter((item) => typeof item.name === 'string' && !invalid(p, item.settings))
  } catch {
    return []
  }
}
export function Saved({
  p,
  scene,
  values,
  load,
}: {
  p: Preset
  scene: string
  values: Settings
  load: (settings: Settings) => void
}) {
  const key = `agentic.profiles.v1.${scene}.${p.id}`
  const [items, setItems] = useState(() => read(key, p))
  const [name, setName] = useState('')
  const [message, setMessage] = useState('')
  function save() {
    const label = name.trim()
    if (!label || invalid(p, values)) return
    const next = [{ name: label, settings: values }, ...items]
    try {
      localStorage.setItem(key, JSON.stringify(next))
      setItems(next)
      setName('')
      setMessage('이 브라우저에 저장했습니다.')
    } catch {
      setMessage('브라우저 저장소를 사용할 수 없습니다.')
    }
  }
  return (
    <details>
      <summary>내 설정 저장 · 불러오기</summary>
      <div className="stack tight">
        {items.length > 0 && (
          <div className="stash">
            <select
              aria-label="저장된 실험 설정"
              value=""
              onChange={(e) => {
                const item = items.find((v) => v.name === e.target.value)
                if (item) {
                  load(item.settings)
                  setMessage(`${item.name} 설정을 불러왔습니다.`)
                }
              }}
            >
              <option value="">불러올 설정 선택</option>
              {items.map((item) => (
                <option key={item.name} value={item.name}>
                  {item.name}
                </option>
              ))}
            </select>
          </div>
        )}
        <div className="stash">
          <input
            type="text"
            aria-label="저장할 설정 이름"
            value={name}
            maxLength={70}
            placeholder="새 설정 이름"
            onChange={(e) => setName(e.target.value)}
          />
          <button
            type="button"
            disabled={!name.trim() || invalid(p, values) || items.some((v) => v.name === name.trim())}
            onClick={save}
          >
            설정 저장
          </button>
        </div>
        <small role="status">{message || '이 브라우저에 추가 지시문을 포함한 설정을 저장합니다.'}</small>
      </div>
    </details>
  )
}
