import { useEffect, useRef, useState } from 'react'

const currentRoute = () => location.hash.slice(1) || 'lab'

export function useRoute() {
  const [route, setRoute] = useState(currentRoute),
    prev = useRef('lab')
  const detail = route.match(/^trial-([a-f0-9]{32})(?:\/io\/(\d+))?$/)
  const aliases: Record<string, string> = {
    astranomy: 'library',
    apple: 'library',
    robolab: 'library',
    results: 'compare',
    workspace: 'lab',
  }
  const sharedGroup = route.match(/^compare-([a-f0-9]{32})$/)?.[1]
  const page = sharedGroup
    ? 'compare'
    : detail
      ? prev.current.startsWith('compare-')
        ? 'compare'
        : prev.current
      : aliases[route] || route
  function go(id: string) {
    location.hash = id
  }
  function openReview(id: string, turn?: number) {
    if (!detail) prev.current = sharedGroup ? route : page
    go(`trial-${id}${turn ? `/io/${turn}` : ''}`)
  }

  useEffect(() => {
    const onRoute = () => {
      setRoute(currentRoute())
      if (!currentRoute().startsWith('trial-')) window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', onRoute)
    return () => window.removeEventListener('hashchange', onRoute)
  }, [])
  return { route, detail, sharedGroup, page, go, openReview, closeReview: () => go(prev.current) }
}
