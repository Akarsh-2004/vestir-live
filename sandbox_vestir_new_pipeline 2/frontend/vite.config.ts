import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// https://vite.dev/config/
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '')
  const backendTarget = (env.VITE_BACKEND_URL || 'http://127.0.0.1:8011').replace(/\/$/, '')

  return {
    // Capacitor WebView loads file assets; relative base required for native builds.
    base: process.env.CAPACITOR === '1' ? './' : '/',
    plugins: [
      react(),
      tailwindcss(),
    ],
    optimizeDeps: {
      entries: ['src/main.tsx'],
    },
    server: {
      port: 5188,
      proxy: {
        '/api': {
          target: backendTarget,
          changeOrigin: true,
          secure: true,
          timeout: 600_000,
          proxyTimeout: 600_000,
        },
        '/data': {
          target: backendTarget,
          changeOrigin: true,
          secure: true,
        },
      },
    },
    build: {
      outDir: 'dist',
      emptyOutDir: mode !== 'development',
      // Never publish source maps to production (would expose original TS source).
      sourcemap: false,
    },
  }
})
