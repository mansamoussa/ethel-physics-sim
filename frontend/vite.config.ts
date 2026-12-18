import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import path from 'node:path'

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: { '@': path.resolve(__dirname, './src') },
  },
  server: {
    port: 5173,
    proxy: {
      // Keeps the frontend on a single origin in development, so the eval
      // harness can drive /embed without a CORS preflight in the way.
      '/api': { target: 'http://127.0.0.1:8000', changeOrigin: true },
    },
  },
})
