import { useEffect, useState } from 'react'
import { api } from '../../shared'
import type { Task } from './useTaskSearch'

interface TaskCatalog {
  available: boolean
  reason: string
  tasks: Task[]
}

export function useTaskCatalog() {
  const [catalog, setCatalog] = useState<TaskCatalog>()
  const [issue, setIssue] = useState('')
  useEffect(() => {
    let closed = false
    api<TaskCatalog>('robolab')
      .then((data) => {
        if (!closed) setCatalog(data)
      })
      .catch((e: unknown) => {
        if (!closed) setIssue(e instanceof Error ? e.message : 'RoboLab 과제 목록을 가져올 수 없습니다.')
      })
    return () => {
      closed = true
    }
  }, [])

  return { catalog, issue }
}
