/** Per-Supabase-user localStorage keys (falls back to legacy global keys). */

export function scopedKey(base: string, userId?: string | null): string {
  return userId ? `${base}:${userId}` : base;
}

export function loadScopedJson<T>(
  base: string,
  userId: string | null | undefined,
  fallback: T,
): T {
  const key = scopedKey(base, userId);
  try {
    const raw = localStorage.getItem(key);
    if (raw) return JSON.parse(raw) as T;
    if (userId) {
      const legacy = localStorage.getItem(base);
      if (legacy) {
        const parsed = JSON.parse(legacy) as T;
        localStorage.setItem(key, legacy);
        return parsed;
      }
    }
  } catch {
    /* use fallback */
  }
  return fallback;
}

export function saveScopedJson(
  base: string,
  userId: string | null | undefined,
  value: unknown,
): void {
  localStorage.setItem(scopedKey(base, userId), JSON.stringify(value));
}
