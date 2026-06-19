import { apiFetch } from './api';
import type { SizeMeasurement, ThemeId, UserProfile } from '../features/settings/constants';
import { DEFAULT_MEASUREMENTS, DEFAULT_PROFILE } from '../features/settings/constants';
import type { Wardrobe } from '../features/settings/types';

export interface RemoteProfile {
  user_id: string;
  display_name: string;
  height: string;
  weight: string;
  photo_path: string;
  photo_url: string;
  theme: ThemeId;
  measurements: SizeMeasurement[];
  wardrobes: Wardrobe[];
}

export function remoteToLocalProfile(remote: RemoteProfile): UserProfile {
  return {
    name: remote.display_name || DEFAULT_PROFILE.name,
    height: remote.height || '',
    weight: remote.weight || '',
    photoUrl: remote.photo_url || '',
    preferences: {
      theme: (remote.theme as ThemeId) || DEFAULT_PROFILE.preferences.theme,
      geminiApiKey: '',
      backendUrl: DEFAULT_PROFILE.preferences.backendUrl,
    },
  };
}

export function localToRemotePatch(profile: UserProfile, measurements: SizeMeasurement[]) {
  return {
    display_name: profile.name,
    height: profile.height,
    weight: profile.weight,
    theme: profile.preferences.theme,
    measurements: measurements.length ? measurements : DEFAULT_MEASUREMENTS,
  };
}

export async function fetchRemoteProfile(): Promise<RemoteProfile | null> {
  const res = await apiFetch('/api/profile');
  if (!res.ok) return null;
  return (await res.json()) as RemoteProfile;
}

export async function saveRemoteProfile(
  profile: UserProfile,
  measurements: SizeMeasurement[],
  wardrobes?: Wardrobe[],
): Promise<RemoteProfile | null> {
  const patch = localToRemotePatch(profile, measurements);
  const body = wardrobes ? { ...patch, wardrobes } : patch;
  const res = await apiFetch('/api/profile', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!res.ok) return null;
  return (await res.json()) as RemoteProfile;
}

export async function uploadProfilePhoto(file: File): Promise<RemoteProfile | null> {
  const form = new FormData();
  form.append('file', file, file.name || 'profile.jpg');
  const res = await apiFetch('/api/profile/photo', { method: 'POST', body: form });
  if (!res.ok) return null;
  return (await res.json()) as RemoteProfile;
}
