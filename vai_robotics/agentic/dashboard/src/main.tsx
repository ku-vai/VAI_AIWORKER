import createCache from '@emotion/cache'
import { CacheProvider, Global } from '@emotion/react'
import { createRoot } from 'react-dom/client'
import { App } from './app/App'
import { base } from './styles/base'
import { controls } from './styles/controls'
import { layout } from './styles/layout'

const nonce = document.querySelector<HTMLMetaElement>('meta[name="style-nonce"]')?.content
const cache = createCache({ key: 'agentic', nonce })
const root = document.getElementById('root')
if (root) {
  createRoot(root).render(
    <CacheProvider value={cache}>
      <Global styles={[base, controls, layout]} />
      <App />
    </CacheProvider>,
  )
}
