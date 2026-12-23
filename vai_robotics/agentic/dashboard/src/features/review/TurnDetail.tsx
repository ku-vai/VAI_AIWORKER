import { memo, useEffect, useState } from 'react'
import type { Turn } from '../../types'
import { TurnContent, type TurnSource } from './TurnContent'

export interface Selection {
  id: string
  number: number
}

interface Detail extends TurnSource {
  turn: Turn
}

export const TurnDetail = memo(function TurnDetail({
  id,
  number,
  phase,
  revision,
}: Selection & { phase?: string; revision?: number }) {
  const [info, load] = useState<Detail>()
  const [issue, setIssue] = useState(false)
  useEffect(() => {
    const controller = new AbortController()
    setIssue(false)
    const query = revision ? `?revision=${revision}` : ''
    fetch(`/api/trials/${id}/turns/${number}${query}`, {
      signal: controller.signal,
      cache: phase ? 'no-store' : 'default',
    })
      .then((res) => {
        if (!res.ok) throw new Error()
        return res.json()
      })
      .then((data) => {
        if (!controller.signal.aborted) load(data)
      })
      .catch(() => {
        if (!controller.signal.aborted) setIssue(true)
      })
    return () => controller.abort()
  }, [id, number, phase, revision])
  if (issue) return <p className="red">추론 내역을 불러올 수 없습니다.</p>
  if (!info) return <p role="status">추론 내역 불러오는 중…</p>
  return <TurnContent trial={info} turn={info.turn} pending={phase === 'planning'} />
})
