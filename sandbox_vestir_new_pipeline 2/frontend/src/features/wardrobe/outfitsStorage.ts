export type OutfitSlot = 'hat' | 'top' | 'bottom' | 'shoes';

export interface LayerOffset {
  x: number;
  y: number;
}

export interface DraftSavedOutfit {
  name: string;
  styleName?: string;
  lockedItemId: string;
  slots: Partial<Record<OutfitSlot, string>>;
  offsets: Record<string, LayerOffset>;
  scales?: Record<string, number>;
}

export interface SavedOutfit extends DraftSavedOutfit {
  id: string;
  createdAt: string;
}

import { scopedKey } from '../../lib/userStorage';

const STORAGE_KEY = 'vestir.savedOutfits.v1';

function canUseStorage(): boolean {
  return typeof window !== 'undefined' && typeof window.localStorage !== 'undefined';
}

function parseSavedOutfits(raw: string | null): SavedOutfit[] {
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter((entry) => {
      if (!entry || typeof entry !== 'object') return false;
      return typeof entry.id === 'string' && typeof entry.lockedItemId === 'string';
    });
  } catch {
    return [];
  }
}

function sanitizeScales(scales: Record<string, number>): Record<string, number> {
  const cleaned: Record<string, number> = {};
  for (const [itemId, scale] of Object.entries(scales || {})) {
    const n = Number(scale);
    if (!Number.isFinite(n)) continue;
    cleaned[itemId] = Math.max(0.45, Math.min(1.75, n));
  }
  return cleaned;
}

function sanitizeOffsets(offsets: Record<string, LayerOffset>): Record<string, LayerOffset> {
  const cleaned: Record<string, LayerOffset> = {};
  for (const [itemId, offset] of Object.entries(offsets || {})) {
    if (!offset) continue;
    const x = Number(offset.x);
    const y = Number(offset.y);
    if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
    cleaned[itemId] = { x, y };
  }
  return cleaned;
}

export function loadSavedOutfits(userId?: string | null): SavedOutfit[] {
  if (!canUseStorage()) return [];
  const key = scopedKey(STORAGE_KEY, userId);
  let raw = window.localStorage.getItem(key);
  if (!raw && userId) raw = window.localStorage.getItem(STORAGE_KEY);
  return parseSavedOutfits(raw);
}

export function persistSavedOutfits(outfits: SavedOutfit[], userId?: string | null): void {
  if (!canUseStorage()) return;
  window.localStorage.setItem(scopedKey(STORAGE_KEY, userId), JSON.stringify(outfits));
}

export function makeSavedOutfit(draft: DraftSavedOutfit): SavedOutfit {
  const id =
    typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
      ? crypto.randomUUID()
      : `outfit_${Date.now()}`;
  const createdAt = new Date().toISOString();
  return {
    id,
    createdAt,
    name: draft.name || 'Saved outfit',
    styleName: draft.styleName,
    lockedItemId: draft.lockedItemId,
    slots: draft.slots || {},
    offsets: sanitizeOffsets(draft.offsets || {}),
    scales: sanitizeScales(draft.scales || {}),
  };
}
