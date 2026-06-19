import { useCallback, useEffect, useRef, useState } from 'react';
import type { Wardrobe } from '../features/settings/types';
import { fetchRemoteProfile, saveRemoteProfile } from '../lib/profileApi';
import { loadScopedJson, saveScopedJson, scopedKey } from '../lib/userStorage';
import { useAuth } from './useAuth';

const STORAGE_KEY = 'vestir_wardrobes';
const ACTIVE_KEY = 'vestir_active_wardrobe_id';

const DEFAULT_WARDROBES: Wardrobe[] = [
  { id: 'main', name: 'Main closet', sort_order: 0 },
];

function loadWardrobes(userId?: string | null): Wardrobe[] {
  const parsed = loadScopedJson<Wardrobe[]>(STORAGE_KEY, userId, []);
  return parsed.length ? parsed : DEFAULT_WARDROBES;
}

function loadActiveId(wardrobes: Wardrobe[], userId?: string | null): string {
  const key = scopedKey(ACTIVE_KEY, userId);
  let saved = localStorage.getItem(key);
  if (!saved && userId) saved = localStorage.getItem(ACTIVE_KEY);
  if (saved && wardrobes.some((w) => w.id === saved)) return saved;
  return wardrobes[0]?.id ?? 'main';
}

export function useWardrobes() {
  const { user } = useAuth();
  const userId = user?.id ?? null;
  const syncTimer = useRef<number | null>(null);

  const [wardrobes, setWardrobes] = useState<Wardrobe[]>(() => loadWardrobes(userId));
  const [activeWardrobeId, setActiveWardrobeId] = useState(() =>
    loadActiveId(loadWardrobes(userId), userId),
  );

  useEffect(() => {
    let cancelled = false;
    if (!userId) {
      const local = loadWardrobes(null);
      setWardrobes(local);
      setActiveWardrobeId(loadActiveId(local, null));
      return;
    }

    void (async () => {
      const remote = await fetchRemoteProfile();
      if (cancelled) return;
      const next = remote?.wardrobes?.length ? remote.wardrobes : loadWardrobes(userId);
      setWardrobes(next);
      setActiveWardrobeId(loadActiveId(next, userId));
      saveScopedJson(STORAGE_KEY, userId, next);
    })();

    return () => {
      cancelled = true;
    };
  }, [userId]);

  const queueRemoteSync = useCallback(
    (next: Wardrobe[]) => {
      if (!userId) return;
      if (syncTimer.current) window.clearTimeout(syncTimer.current);
      syncTimer.current = window.setTimeout(() => {
        void (async () => {
          const remote = await fetchRemoteProfile();
          if (!remote) return;
          const profilePatch = {
            name: remote.display_name,
            height: remote.height,
            weight: remote.weight,
            photoUrl: remote.photo_url,
            preferences: { theme: remote.theme, geminiApiKey: '', backendUrl: '' },
          };
          await saveRemoteProfile(profilePatch, remote.measurements || [], next);
        })();
      }, 600);
    },
    [userId],
  );

  useEffect(() => {
    saveScopedJson(STORAGE_KEY, userId, wardrobes);
    queueRemoteSync(wardrobes);
  }, [wardrobes, userId, queueRemoteSync]);

  useEffect(() => {
    localStorage.setItem(scopedKey(ACTIVE_KEY, userId), activeWardrobeId);
  }, [activeWardrobeId, userId]);

  const addWardrobe = useCallback((name: string) => {
    const trimmed = name.trim();
    if (!trimmed) return;
    const id = `w_${Date.now().toString(36)}`;
    setWardrobes((prev) => [
      ...prev,
      { id, name: trimmed, sort_order: prev.length },
    ]);
    setActiveWardrobeId(id);
  }, []);

  const deleteWardrobe = useCallback(
    (id: string) => {
      setWardrobes((prev) => {
        if (prev.length <= 1) return prev;
        const next = prev.filter((w) => w.id !== id);
        if (activeWardrobeId === id) {
          setActiveWardrobeId(next[0]?.id ?? 'main');
        }
        return next;
      });
    },
    [activeWardrobeId],
  );

  const renameWardrobe = useCallback((id: string, name: string) => {
    const trimmed = name.trim();
    if (!trimmed) return;
    setWardrobes((prev) =>
      prev.map((w) => (w.id === id ? { ...w, name: trimmed } : w)),
    );
  }, []);

  return {
    wardrobes,
    activeWardrobeId,
    setActiveWardrobeId,
    addWardrobe,
    deleteWardrobe,
    renameWardrobe,
  };
}
