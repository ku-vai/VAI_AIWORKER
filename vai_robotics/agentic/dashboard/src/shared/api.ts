export async function api<T>(path: string, body?: object, keepalive = false): Promise<T> {
  const response = await fetch(
    `/api/${path}`,
    body
      ? {
          method: 'POST',
          keepalive,
          headers: { 'Content-Type': 'application/json', 'X-Agentic': '1' },
          body: JSON.stringify(body),
        }
      : {},
  )
  if (!response.ok)
    throw new Error((await response.json().catch(() => ({}))).error || '서버 응답을 확인하세요.')
  return response.json()
}

import type { Trial } from '../types'
export const media = (r: Pick<Trial, 'id'>, file: string) => `/media/${r.id}/${file}`
