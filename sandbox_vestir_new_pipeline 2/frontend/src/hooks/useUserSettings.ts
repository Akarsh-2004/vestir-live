import { useCallback, useEffect, useRef, useState } from 'react';
import {
  DEFAULT_MEASUREMENTS,
  DEFAULT_PROFILE,
  type SizeMeasurement,
  type ThemeId,
  type UserProfile,
} from '../features/settings/constants';
import {
  fetchRemoteProfile,
  remoteToLocalProfile,
  saveRemoteProfile,
  uploadProfilePhoto,
} from '../lib/profileApi';
import { loadScopedJson, saveScopedJson } from '../lib/userStorage';
import { useAuth } from './useAuth';

const PROFILE_KEY = 'vestir_profile';
const MEASUREMENTS_KEY = 'vestir_measurements';
const THEME_KEY = 'vestir_theme';

function normalizeProfile(parsed: Partial<UserProfile>): UserProfile {
  const theme = (parsed.preferences?.theme || 'warm') as ThemeId;
  const safeTheme = theme === ('light' as ThemeId) ? 'warm' : theme;
  return {
    ...DEFAULT_PROFILE,
    ...parsed,
    preferences: {
      ...DEFAULT_PROFILE.preferences,
      ...parsed.preferences,
      theme: safeTheme,
    },
  };
}

function loadLocalProfile(userId?: string | null): UserProfile {
  return normalizeProfile(
    loadScopedJson<Partial<UserProfile>>(PROFILE_KEY, userId, DEFAULT_PROFILE),
  );
}

function loadLocalMeasurements(userId?: string | null): SizeMeasurement[] {
  const saved = loadScopedJson<SizeMeasurement[]>(MEASUREMENTS_KEY, userId, []);
  if (!saved.length) return DEFAULT_MEASUREMENTS;
  return DEFAULT_MEASUREMENTS.map((def) => {
    const match = saved.find((m) => m.label === def.label);
    return match ? { ...def, value: match.value, unit: match.unit || def.unit } : def;
  });
}

export function applyTheme(theme: ThemeId) {
  const root = document.documentElement;
  if (!theme || theme === 'warm') {
    root.removeAttribute('data-theme');
  } else {
    root.setAttribute('data-theme', theme);
  }
  localStorage.setItem(THEME_KEY, theme);
}

/** Read profile for try-on prefill (URL from Supabase when synced). */
export function getStoredProfile(userId?: string | null): UserProfile {
  return loadLocalProfile(userId);
}

export function useUserSettings() {
  const { user } = useAuth();
  const userId = user?.id ?? null;
  const syncTimer = useRef<number | null>(null);

  const [profile, setProfile] = useState<UserProfile>(() => loadLocalProfile(userId));
  const [measurements, setMeasurements] = useState<SizeMeasurement[]>(() =>
    loadLocalMeasurements(userId),
  );
  const [savedFlash, setSavedFlash] = useState(false);
  const [syncing, setSyncing] = useState(false);

  useEffect(() => {
    let cancelled = false;
    if (!userId) {
      setProfile(loadLocalProfile(null));
      setMeasurements(loadLocalMeasurements(null));
      return;
    }

    void (async () => {
      setSyncing(true);
      const remote = await fetchRemoteProfile();
      if (cancelled) return;
      if (remote) {
        setProfile(remoteToLocalProfile(remote));
        setMeasurements(
          remote.measurements?.length ? remote.measurements : DEFAULT_MEASUREMENTS,
        );
        saveScopedJson(PROFILE_KEY, userId, remoteToLocalProfile(remote));
        saveScopedJson(MEASUREMENTS_KEY, userId, remote.measurements || DEFAULT_MEASUREMENTS);
      } else {
        setProfile(loadLocalProfile(userId));
        setMeasurements(loadLocalMeasurements(userId));
      }
      setSyncing(false);
    })();

    return () => {
      cancelled = true;
    };
  }, [userId]);

  const queueRemoteSync = useCallback(
    (nextProfile: UserProfile, nextMeasurements: SizeMeasurement[]) => {
      if (!userId) return;
      if (syncTimer.current) window.clearTimeout(syncTimer.current);
      syncTimer.current = window.setTimeout(() => {
        void saveRemoteProfile(nextProfile, nextMeasurements);
      }, 600);
    },
    [userId],
  );

  useEffect(() => {
    saveScopedJson(PROFILE_KEY, userId, profile);
    applyTheme(profile.preferences.theme);
    queueRemoteSync(profile, measurements);
  }, [profile, userId, queueRemoteSync, measurements]);

  useEffect(() => {
    saveScopedJson(MEASUREMENTS_KEY, userId, measurements);
    queueRemoteSync(profile, measurements);
  }, [measurements, userId, profile, queueRemoteSync]);

  const flashSaved = useCallback(() => {
    setSavedFlash(true);
    const t = window.setTimeout(() => setSavedFlash(false), 2000);
    return () => window.clearTimeout(t);
  }, []);

  const setTheme = useCallback(
    (theme: ThemeId) => {
      setProfile((p) => ({ ...p, preferences: { ...p.preferences, theme } }));
      flashSaved();
    },
    [flashSaved],
  );

  const updateProfile = useCallback((patch: Partial<UserProfile>) => {
    setProfile((p) => ({ ...p, ...patch }));
  }, []);

  const updatePreferences = useCallback((patch: Partial<UserProfile['preferences']>) => {
    setProfile((p) => ({ ...p, preferences: { ...p.preferences, ...patch } }));
  }, []);

  const updateMeasurement = useCallback((label: string, value: string) => {
    setMeasurements((prev) => prev.map((m) => (m.label === label ? { ...m, value } : m)));
  }, []);

  const setPhotoUrl = useCallback((photoUrl: string) => {
    setProfile((p) => ({ ...p, photoUrl }));
    flashSaved();
  }, [flashSaved]);

  const uploadPhoto = useCallback(
    async (file: File) => {
      if (!userId) return false;
      setSyncing(true);
      const remote = await uploadProfilePhoto(file);
      setSyncing(false);
      if (!remote?.photo_url) return false;
      setProfile((p) => ({ ...p, photoUrl: remote.photo_url }));
      flashSaved();
      return true;
    },
    [flashSaved, userId],
  );

  const filledMeasurementCount = measurements.filter((m) => m.value.trim()).length;

  return {
    profile,
    measurements,
    savedFlash,
    syncing,
    filledMeasurementCount,
    setTheme,
    updateProfile,
    updatePreferences,
    updateMeasurement,
    setPhotoUrl,
    uploadPhoto,
    flashSaved,
  };
}
