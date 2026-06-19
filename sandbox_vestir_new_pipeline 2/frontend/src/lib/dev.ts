/** Local-only dev shortcuts (never enable in production builds). */

function isLocalHost(): boolean {
  if (typeof window === 'undefined') return false;
  const host = window.location.hostname;
  return host === 'localhost' || host === '127.0.0.1';
}

/** Skip Supabase sign-in on localhost — for testing live scan without login. */
export function shouldSkipAuthDev(): boolean {
  return import.meta.env.VITE_DEV_SKIP_AUTH === 'true' && isLocalHost();
}
