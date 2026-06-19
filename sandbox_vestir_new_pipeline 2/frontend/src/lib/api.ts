import { Capacitor } from '@capacitor/core';
import { getAccessToken, getSupabase, refreshAccessToken } from './supabase';

const PROFILE_KEY = 'vestir_profile';

/** Backend base URL (no trailing slash). */
export function getBackendUrl(): string {
  const env = import.meta.env.VITE_BACKEND_URL;
  if (typeof env === 'string' && env.trim()) {
    return env.trim().replace(/\/$/, '');
  }
  try {
    const raw = localStorage.getItem(PROFILE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as { preferences?: { backendUrl?: string } };
      const url = parsed?.preferences?.backendUrl;
      if (url?.trim()) return url.trim().replace(/\/$/, '');
    }
  } catch {
    /* use default */
  }
  return 'http://127.0.0.1:8011';
}

export function isNativeApp(): boolean {
  return Capacitor.isNativePlatform();
}

function isLocalDevHost(): boolean {
  if (typeof window === 'undefined') return false;
  const host = window.location.hostname;
  return host === 'localhost' || host === '127.0.0.1';
}

function isLocalBackendUrl(url: string): boolean {
  try {
    const host = new URL(url).hostname;
    return host === 'localhost' || host === '127.0.0.1';
  } catch {
    return url.includes('127.0.0.1') || url.includes('localhost');
  }
}

/** Build-time backend URL from .env only (not localStorage). */
function envBackendUrl(): string | null {
  const env = import.meta.env.VITE_BACKEND_URL;
  if (typeof env === 'string' && env.trim()) {
    return env.trim().replace(/\/$/, '');
  }
  return null;
}

/**
 * True when API/asset requests must hit the backend host directly (no Vite proxy).
 * In dev: proxy only when VITE_BACKEND_URL is unset or points at localhost.
 * Remote hosts (Render) are called directly — the Vite proxy often returns 502
 * during long ML jobs even when the upstream API is healthy.
 * Set VITE_DEV_USE_PROXY=true to force proxy (not recommended for Render).
 */
export function useAbsoluteApi(): boolean {
  if (isNativeApp()) return true;
  if (import.meta.env.DEV && isLocalDevHost()) {
    if (import.meta.env.VITE_DEV_USE_PROXY === 'true') return false;
    const fromEnv = envBackendUrl();
    if (fromEnv) return !isLocalBackendUrl(fromEnv);
    return false;
  }
  if (envBackendUrl()) return true;
  if (typeof window === 'undefined') return false;
  return !isLocalDevHost();
}

if (import.meta.env.DEV && typeof window !== 'undefined') {
  const direct = useAbsoluteApi();
  const target = direct ? getBackendUrl() : `vite proxy → ${envBackendUrl() || 'http://127.0.0.1:8011'}`;
  console.info(`[Vestir] API mode: ${direct ? 'direct' : 'proxy'} (${target})`);
}

export function apiUrl(path: string): string {
  const p = path.startsWith('/') ? path : `/${path}`;
  if (useAbsoluteApi()) return `${getBackendUrl()}${p}`;
  return p;
}

async function authHeaders(existing?: HeadersInit): Promise<Headers> {
  const headers = new Headers(existing);
  if (!headers.has('Authorization')) {
    const token = await getAccessToken();
    if (token) headers.set('Authorization', `Bearer ${token}`);
  }
  return headers;
}

export async function apiFetch(path: string, init?: RequestInit): Promise<Response> {
  let headers = await authHeaders(init?.headers);
  let res = await fetch(apiUrl(path), { ...init, headers });

  if (res.status === 401 && getSupabase()) {
    const refreshed = await refreshAccessToken();
    if (refreshed) {
      headers = new Headers(init?.headers);
      headers.set('Authorization', `Bearer ${refreshed}`);
      res = await fetch(apiUrl(path), { ...init, headers });
    }
  }

  return res;
}

export function resolveAssetUrl(path?: string): string {
  if (!path) return '';
  if (path.startsWith('http://') || path.startsWith('https://')) return path;

  let webPath = path.replace(/\\/g, '/');

  // Normalize Render/docker absolute paths: /var/data/data/storage/crops/foo.png
  const storageIdx = webPath.indexOf('data/storage/');
  if (storageIdx >= 0) {
    webPath = webPath.slice(storageIdx);
  } else {
    const winAbs = /^[a-zA-Z]:[/\\]/;
    if (winAbs.test(webPath) || webPath.startsWith('\\\\')) {
      const name = webPath.split('/').pop() || '';
      if (name) webPath = `data/storage/crops/${name}`;
    }
  }

  const normalized = webPath.startsWith('/') ? webPath : `/${webPath}`;
  if (useAbsoluteApi()) return `${getBackendUrl()}${normalized}`;
  return normalized;
}
