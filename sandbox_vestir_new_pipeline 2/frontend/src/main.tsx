import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import { applyTheme } from './hooks/useUserSettings'
import type { ThemeId } from './features/settings/constants'
import './index.css'
import './mobile.css'
import App from './App.tsx'

const rawTheme = localStorage.getItem('vestir_theme') || 'warm'
const savedTheme = (rawTheme === 'light' ? 'warm' : rawTheme) as ThemeId
applyTheme(savedTheme)

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
