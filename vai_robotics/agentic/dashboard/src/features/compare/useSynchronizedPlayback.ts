import { useRef, useState } from 'react'
import { videoAvailable } from '../../shared'
import type { Trial } from '../../types'

type Variant = 'motion' | 'full'

export function useSynchronizedPlayback(rows: Trial[]) {
  const [selected, setKind] = useState<Variant>()
  const kind = selected ?? (rows.some((r) => videoAvailable(r, 'motion')) ? 'motion' : 'full')
  const [speed, setSpeed] = useState(1)
  const [playing, setPlaying] = useState(false)
  const [issue, setIssue] = useState('')
  const host = useRef<HTMLElement>(null)
  const players = () => Array.from(host.current?.querySelectorAll('video') ?? [])
  const updatePlaying = () => {
    const active = players().some((v) => !v.paused && !v.ended)
    if (active) setKind(kind)
    setPlaying(active)
  }
  const pause = () => {
    for (const v of players()) v.pause()
    setPlaying(false)
  }
  const reset = () => {
    pause()
    for (const v of players()) v.currentTime = 0
  }
  function changeKind(next: string) {
    if (next === kind || (next !== 'motion' && next !== 'full')) return
    pause()
    setIssue('')
    setKind(next)
  }
  function changeSpeed(next: number) {
    setSpeed(next)
    for (const v of players()) v.playbackRate = next
  }
  async function play() {
    if (playing) return pause()
    const list = players().filter((v) => !v.error)
    if (!list.length) {
      setIssue('영상 재생을 시작할 수 없습니다.')
      return
    }
    const restart = list.every((v) => v.ended)
    setIssue('')
    try {
      await Promise.all(
        list
          .filter((v) => restart || !v.ended)
          .map((v) => {
            if (restart) v.currentTime = 0
            v.playbackRate = speed
            return v.play()
          }),
      )
    } catch (error) {
      // A tab change or a pause can cancel a pending play request.
      if (error instanceof DOMException && error.name === 'AbortError') return
      if (!list.some((v) => host.current?.contains(v))) return
      pause()
      setIssue('영상 재생을 시작할 수 없습니다.')
    }
  }
  function mediaError() {
    updatePlaying()
    setIssue('일부 영상을 불러오지 못했습니다.')
  }
  return {
    host,
    playing,
    kind,
    speed,
    issue,
    play,
    pause,
    reset,
    changeKind,
    changeSpeed,
    updatePlaying,
    mediaError,
  }
}
