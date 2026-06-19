import { Capacitor } from '@capacitor/core';
import { createClient, type Session, type SupabaseClient } from '@supabase/supabase-js';

const SUPABASE_URL =
  import.meta.env.VITE_SUPABASE_URL?.trim()
  || 'https://lpmmverqtixejgbgcvkk.supabase.co';

const SUPABASE_ANON_KEY =
  import.meta.env.VITE_SUPABASE_ANON_KEY?.trim()
  || import.meta.env.VITE_VESTIR_INTEGRATION_ANON_PUBLIC?.trim()
  || '';

let client: SupabaseClient | null = null;

export function isSupabaseConfigured(): boolean {
  return Boolean(SUPABASE_URL && SUPABASE_ANON_KEY);
}

/** Where Supabase OAuth should return after Google sign-in. */
export function getAuthRedirectUrl(): string {
  const custom = import.meta.env.VITE_AUTH_REDIRECT_URL?.trim();
  if (custom) return custom;
  if (Capacitor.isNativePlatform()) return 'capacitor://localhost';
  return window.location.origin;
}

export function getSupabase(): SupabaseClient | null {
  if (!isSupabaseConfigured()) return null;
  if (!client) {
    client = createClient(SUPABASE_URL, SUPABASE_ANON_KEY, {
      auth: {
        persistSession: true,
        autoRefreshToken: true,
        detectSessionInUrl: true,
      },
    });
  }
  return client;
}

/** Force-refresh the Supabase session and return a new access token, if possible. */
export async function refreshAccessToken(): Promise<string | null> {
  const sb = getSupabase();
  if (!sb) return null;
  const { data, error } = await sb.auth.refreshSession();
  if (error || !data.session?.access_token) return null;
  return data.session.access_token;
}

/**
 * Return a valid access token for API calls.
 * Refreshes proactively when near expiry and validates with Supabase when needed.
 */
export async function getAccessToken(): Promise<string | null> {
  const sb = getSupabase();
  if (!sb) return null;

  const { data: { session } } = await sb.auth.getSession();
  if (!session?.access_token) return null;

  const now = Math.floor(Date.now() / 1000);
  const expiresAt = session.expires_at ?? 0;
  const expiresSoon = expiresAt > 0 && expiresAt <= now + 60;

  if (expiresSoon) {
    const refreshed = await refreshAccessToken();
    if (refreshed) return refreshed;
  }

  const { error: userError } = await sb.auth.getUser();
  if (userError) {
    const refreshed = await refreshAccessToken();
    return refreshed ?? null;
  }

  const { data: { session: latest } } = await sb.auth.getSession();
  return latest?.access_token ?? session.access_token;
}

export function supabasePublicStorageUrl(relativePath: string): string | null {
  if (!SUPABASE_URL || !relativePath) return null;
  const bucket = import.meta.env.VITE_SUPABASE_STORAGE_BUCKET?.trim() || 'wardrobe';
  let key = relativePath.replace(/\\/g, '/').replace(/^\//, '');
  if (key.startsWith('data/storage/')) key = key.slice('data/storage/'.length);
  return `${SUPABASE_URL}/storage/v1/object/public/${bucket}/${key}`;
}

export type { Session };
