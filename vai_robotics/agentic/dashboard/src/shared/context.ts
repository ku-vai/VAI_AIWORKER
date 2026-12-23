import { createContext, useContext } from 'react'
import type { LabContext } from '../types'
export const Lab = createContext<LabContext | null>(null)
export function useLab() {
  const ctx = useContext(Lab)
  if (!ctx) throw new Error('Agentic provider missing')
  return ctx
}
