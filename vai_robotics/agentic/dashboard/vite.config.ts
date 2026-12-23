import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

const target = process.env.AGENTIC_API ?? 'http://127.0.0.1:8767'
const proxy = { target, changeOrigin: false }
export default defineConfig({
  plugins: [react()],
  server: { host: '127.0.0.1', proxy: { '/api': { ...proxy, ws: true }, '/media': proxy } },
  build: {
    // Three.js loads on demand in the 3D viewport.
    chunkSizeWarningLimit: 650,
    license: { fileName: 'THIRD_PARTY_LICENSES.md' },
    rolldownOptions: {
      output: {
        entryFileNames: 'agentic.js',
        assetFileNames: 'agentic.[ext]',
      },
    },
  },
})
