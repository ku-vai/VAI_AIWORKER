import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from '../../shared/api'

export type Point = [number, number, number]
export interface Hand {
  wrist_mm: Point
  low_mm: Point
  violations: { axis: string; value_mm: number; limit_mm: number }[]
}
export interface Posture {
  q: number[]
  left: Hand
  right: Hand
}
export interface Inspection {
  route: 'reset' | 'unfold' | 'bringup'
  joint_names: string[]
  frame: 'sg2_control'
  current: Posture
  steps: (Posture & { name: string })[]
  at_target: boolean
  controlled: boolean
  source_stamp_ns: string
  fold: {
    error: string
    segments: {
      samples: number
      wrist_y_abs_max_mm: number
      wrist_z_min_mm: number
      desk_gap_mm: number
      arm_gap_mm: number
    }[]
    clearance_mm: number
    desk_margin_mm: number
    near_x_mm: number
    top_z_mm: number
    sample_deg: number
  }
}

export function useSnapshot(session: string, operation: 'reset' | 'bringup') {
  const [data, setData] = useState<Inspection>()
  const [error, setError] = useState('')
  const request = useRef(0)
  const refresh = useCallback(() => {
    const id = ++request.current
    setError('')
    setData(undefined)
    api<Inspection>('sg2/pose', { session, operation }).then(
      (result) => {
        if (id === request.current) setData(result)
      },
      (e) => {
        if (id === request.current)
          setError(e instanceof Error ? e.message : '관절값을 확인할 수 없습니다.')
      },
    )
  }, [session, operation])
  useEffect(() => {
    refresh()
    return () => {
      request.current++
    }
  }, [refresh])
  return { data, error, refresh }
}
