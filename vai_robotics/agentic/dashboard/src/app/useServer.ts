import { useCallback, useEffect, useRef, useState } from 'react'
import { api, toggle, usesDepthCameras } from '../shared'
import type { Catalog, Settings, State, Trial, Variant } from '../types'
import { useOperator } from './useOperator'
export function useServer() {
  const [s, setState] = useState<State | null>(null),
    [records, setRecords] = useState<Trial[]>([])
  const [catalog, setCatalog] = useState<Catalog | null>(null),
    [error, setError] = useState(''),
    [offline, setOffline] = useState(false)
  const [posting, setPosting] = useState(false),
    [dialog, setDialog] = useState('')
  const [setups, setSetups] = useState(['direct', 'agentic', 'amp1']),
    [models, setModels] = useState<string[]>([])
  const [policy, setPolicy] = useState('manual')
  const [drafts, setDrafts] = useState<Record<string, Settings>>({})
  const [savedOrder, setSavedOrder] = useState<Variant[]>([])
  const [variants, setVariants] = useState<Variant[]>([])
  const [colorWrists, setColorWrists] = useState<string[] | undefined>()
  const [depthWrists, setDepthWrists] = useState<string[] | undefined>()
  const withDepth = usesDepthCameras(catalog?.arm_presets.find((p) => p.id === policy))
  const [budgets, setBudgets] = useState<Record<string, string>>({})
  const [extraTasks, setExtraTasks] = useState<string[]>([])
  const [seedCount, setSeedCount] = useState(1)
  const [repeats, setRepeats] = useState(1),
    [instruction, setInstruction] = useState(''),
    [model, setModel] = useState('')
  const [group, setGroup] = useState(''),
    [picked, setPicked] = useState<string[]>([])
  const revision = useRef(0),
    trialVersion = useRef(''),
    taskSession = useRef(''),
    environment = useRef('')
  const { operator, stop, stopping, stopFailed, resume } = useOperator(
    s?.mode === 'real' && s.busy ? s.live.group : undefined,
    offline,
  )
  const locked = useRef(false),
    ready = useRef(false),
    tracking = useRef('')
  const update = useCallback(async (data: State, rev: number, reload = false) => {
    const changed = reload || data.gallery_cursor !== trialVersion.current
    const delta = changed
      ? await api<{ reset: boolean; cursor: string; trials: Trial[] }>(
          `trials?after=${encodeURIComponent(trialVersion.current)}`,
        )
      : null
    if (rev !== revision.current) return
    if (delta) {
      if (delta.reset) setRecords(delta.trials)
      else if (delta.trials.length)
        setRecords((old) => {
          const merged = new Map(old.map((r) => [r.id, r]))
          for (const r of delta.trials) merged.set(r.id, r)
          return [...merged.values()].sort((a, b) => b.created.localeCompare(a.created))
        })
      trialVersion.current = delta.cursor
    }
    if (!ready.current) {
      setModels(data.models.slice(0, 1))
      setModel(data.models[0] ?? '')
      ready.current = true
    }
    const target = data.mode === 'real' ? data.session : data.scene
    if (environment.current !== target) {
      if (target === 'tabletop') setSetups(['saycan', 'inner-monologue', 'code-as-policies'])
      else if (environment.current === 'tabletop') setSetups(['direct', 'agentic', 'amp1'])
      setDrafts({})
      setVariants([])
      environment.current = target
      setPolicy(data.preset ?? 'manual')
      const restored = data.live.camera_views?.slice(1)
      if (restored && (data.mode === 'real' || data.scene === 'shirt')) {
        if (data.preset === 'amp1' || data.preset === 'amp1-rgbd') setDepthWrists(restored)
        else setColorWrists(restored)
      }
    }
    const nextTaskSession = data.task ? data.session : ''
    if (taskSession.current !== nextTaskSession) {
      taskSession.current = nextTaskSession
      setExtraTasks([])
      setSeedCount(1)
      setSavedOrder([])
      setInstruction(data.task_instruction ?? '')
    }
    setState(data)
    setOffline(false)
    if (!data.busy && tracking.current && data.live.group === tracking.current) {
      setGroup(tracking.current)
      tracking.current = ''
    }
  }, [])
  useEffect(() => {
    let closed = false,
      timer: number | undefined,
      loaded = false
    async function poll() {
      const rev = revision.current
      let pollFast = false
      try {
        if (!loaded) {
          const data = await api<Catalog>('studies')
          if (closed) return
          setCatalog(data)
          loaded = true
        }
        if (!locked.current) {
          const data = await api<State>('state')
          pollFast = data.busy || data.encoding_count > 0
          if (!closed && !locked.current && rev === revision.current) await update(data, rev)
        }
      } catch {
        if (!closed) setOffline(true)
      }
      if (!closed) timer = window.setTimeout(poll, pollFast ? 300 : 1400)
    }
    poll()
    return () => {
      closed = true
      clearTimeout(timer)
    }
  }, [update])
  async function post(path: string, body: Record<string, unknown>) {
    if (locked.current) return
    const rev = ++revision.current
    locked.current = true
    setPosting(true)
    setError('')
    try {
      const { operator_token: token, ...data } = await api<State & { operator_token?: string }>(
        path,
        body,
      )
      if (
        (path === 'run' || path === 'bringup' || path === 'reset') &&
        token &&
        data.live.group &&
        data.mode === 'real' &&
        data.busy
      )
        operator.current = { group: data.live.group, token }
      if (path === 'run' && body.compare) {
        tracking.current = data.live.group || ''
        setGroup(data.live.group || '')
        setPicked([])
      }
      await update(data, rev, path === 'rate')
      return data
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      locked.current = false
      setPosting(false)
    }
  }
  return {
    s,
    catalog,
    records,
    post,
    posting,
    offline,
    models,
    setModels,
    setups,
    setSetups,
    drafts,
    setDrafts,
    savedOrder,
    setSavedOrder,
    variants,
    setVariants,
    budgets,
    setBudgets,
    policy,
    setPolicy,
    wristCameras: withDepth ? depthWrists : colorWrists,
    setWristCameras: withDepth ? setDepthWrists : setColorWrists,
    extraTasks,
    setExtraTasks,
    model,
    setModel,
    instruction,
    setInstruction,
    seedCount,
    setSeedCount,
    repeats,
    setRepeats,
    setDialog,
    group,
    setGroup,
    picked,
    setPicked,
    select: (id: string) => setPicked((ids) => toggle(ids, id)),
    error,
    setError,
    stop,
    resume,
    stopping,
    stopFailed,
    dialog,
  }
}
