import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../shared'
import type { State } from '../types'

type Operator = { group: string; token: string }

export function useOperator(group: string | undefined, offline: boolean) {
  const operator = useRef<Operator | undefined>(undefined)
  const [requested, setRequested] = useState('')
  const [failed, setFailed] = useState('')
  const [resuming, setResuming] = useState(false)

  // Stop bypasses the ordinary form lock. Stop renewing even if the request is lost.
  const stop = useCallback(() => {
    if (!group) return
    if (operator.current?.group === group) operator.current = undefined
    setRequested(group)
    setFailed('')
    api('control', { group, action: 'stop' }, true).catch(() => setFailed(group))
  }, [group])

  const resume = useCallback(async () => {
    const current = operator.current
    if (
      !group ||
      current?.group !== group ||
      offline ||
      resuming ||
      !document.hasFocus() ||
      document.hidden
    )
      return
    setResuming(true)
    try {
      await api('control', { group, action: 'resume', token: current.token, focused: true })
    } catch {
      if (operator.current === current) stop()
    } finally {
      setResuming(false)
    }
  }, [group, offline, resuming, stop])

  useEffect(() => {
    if (!group) {
      operator.current = undefined
      return
    }
    const key = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !e.repeat) {
        e.preventDefault()
        stop()
      }
    }
    const hidden = () => {
      if (operator.current?.group === group && document.visibilityState !== 'visible') stop()
    }
    const leave = () => {
      if (operator.current?.group === group) stop()
    }
    let pending = false
    const pulse = () => {
      const current = operator.current
      if (current?.group !== group || offline || pending || document.visibilityState !== 'visible')
        return
      pending = true
      const focused = document.hasFocus()
      api('control', { group, action: 'pulse', token: current.token, focused })
        .catch(async () => {
          // A completed run can reject the last pulse before the next state poll.
          // Never renew a link after a failed heartbeat.
          if (operator.current !== current) return
          operator.current = undefined
          const state = await api<State>('state').catch(() => null)
          if (!state || (state.busy && state.live.group === group)) stop()
        })
        .finally(() => {
          pending = false
          if (operator.current === current && focused !== document.hasFocus()) pulse()
        })
    }
    pulse()
    const timer = window.setInterval(pulse, 350)
    window.addEventListener('focus', pulse)
    window.addEventListener('blur', pulse)
    window.addEventListener('keydown', key, true)
    document.addEventListener('visibilitychange', hidden)
    window.addEventListener('pagehide', leave)
    return () => {
      window.clearInterval(timer)
      window.removeEventListener('focus', pulse)
      window.removeEventListener('blur', pulse)
      window.removeEventListener('keydown', key, true)
      document.removeEventListener('visibilitychange', hidden)
      window.removeEventListener('pagehide', leave)
    }
  }, [group, offline, stop])

  return {
    operator,
    resume: group && operator.current?.group === group && !resuming ? resume : undefined,
    stop,
    stopping: !!group && requested === group,
    stopFailed: !!group && failed === group,
  }
}
