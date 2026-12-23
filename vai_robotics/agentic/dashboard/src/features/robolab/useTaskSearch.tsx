import { Search } from 'lucide-react'
import { useState } from 'react'
import { taskName } from '../../shared'

export interface Task {
  id: string
  tags: string[]
  instruction: { default: string; vague?: string; specific?: string }
}

export function useTaskSearch(tasks: Task[]) {
  const [query, search] = useState('')
  const [tag, filterBy] = useState('')
  const tags = [...new Set(tasks.flatMap((t) => t.tags))].sort()
  const keywords = query.toLowerCase().trim().split(/\s+/)
  const results = tasks.filter((t) => {
    if (tag && !t.tags.includes(tag)) return false
    const text = [t.id, taskName(t.id), ...t.tags, ...Object.values(t.instruction)]
      .join(' ')
      .toLowerCase()
    return keywords.every((word) => text.includes(word))
  })
  const filters = (
    <div className="filters">
      <div>
        <Search />
        <input
          type="search"
          value={query}
          onChange={(e) => search(e.target.value)}
          placeholder="과제 이름이나 지시 검색"
          aria-label="RoboLab 과제 검색"
        />
      </div>
      <select aria-label="과제 태그 필터" value={tag} onChange={(e) => filterBy(e.target.value)}>
        <option value="">모든 태그</option>
        {tags.map((t) => (
          <option value={t} key={t}>
            {t}
          </option>
        ))}
      </select>
    </div>
  )
  const reset = () => {
    search('')
    filterBy('')
  }
  return { results, filters, reset }
}
