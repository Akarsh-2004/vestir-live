import { apiFetch } from '../../lib/api';
import type { WardrobeItem } from '../wardrobe/types';
import type { Slot } from './slotProfiles';

export interface FinishFitSuggestionEntry {
  item: WardrobeItem;
  score: number;
  points?: number;
  guidance_label?: string;
  guidance_tier?: 'strong' | 'works' | 'care';
  guidance_color?: string;
}

export interface FinishFitCachedResponse {
  locked_item: WardrobeItem;
  style_name: string;
  explanation: string;
  suggestions: Record<string, FinishFitSuggestionEntry[]>;
}

export interface RankCandidateCached {
  item: WardrobeItem;
  score: number;
  points?: number;
  guidance_label?: string;
  guidance_tier?: 'strong' | 'works' | 'care';
  guidance_color?: string;
  slot?: Slot;
}

const SUGGESTION_TTL_MS = 5 * 60 * 1000;

const suggestionCache = new Map<string, { data: FinishFitCachedResponse; ts: number }>();
const rankCache = new Map<string, RankCandidateCached[]>();
const inflightSuggestions = new Map<string, Promise<FinishFitCachedResponse | null>>();
const inflightRank = new Map<string, Promise<RankCandidateCached[]>>();

export function rankCacheKey(lockItemId: string, selectedIds: string[]): string {
  return `${lockItemId}|${[...selectedIds].sort().join(',')}`;
}

export function getCachedFinishFit(itemId: string): FinishFitCachedResponse | null {
  const row = suggestionCache.get(itemId);
  if (!row) return null;
  if (Date.now() - row.ts > SUGGESTION_TTL_MS) {
    suggestionCache.delete(itemId);
    return null;
  }
  return row.data;
}

export function prefetchFinishFit(itemId: string): void {
  void fetchFinishFit(itemId);
}

export async function fetchFinishFit(itemId: string): Promise<FinishFitCachedResponse | null> {
  const cached = getCachedFinishFit(itemId);
  if (cached) return cached;

  const existing = inflightSuggestions.get(itemId);
  if (existing) return existing;

  const promise = (async () => {
    try {
      const res = await apiFetch(`/api/finish-fit/${itemId}`);
      if (!res.ok) return null;
      const data = (await res.json()) as FinishFitCachedResponse;
      suggestionCache.set(itemId, { data, ts: Date.now() });
      return data;
    } catch {
      return null;
    } finally {
      inflightSuggestions.delete(itemId);
    }
  })();

  inflightSuggestions.set(itemId, promise);
  return promise;
}

export function getCachedRankScores(lockItemId: string, selectedIds: string[]): RankCandidateCached[] | null {
  return rankCache.get(rankCacheKey(lockItemId, selectedIds)) ?? null;
}

/** One rank call per outfit state (all categories); filter chips read from cache. */
export async function fetchRankScores(
  lockItemId: string,
  selectedIds: string[],
): Promise<RankCandidateCached[]> {
  const key = rankCacheKey(lockItemId, selectedIds);
  const cached = rankCache.get(key);
  if (cached) return cached;

  const existing = inflightRank.get(key);
  if (existing) return existing;

  const promise = (async () => {
    try {
      const res = await apiFetch('/api/finish-fit/rank', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          lock_item_id: lockItemId,
          selected_ids: selectedIds,
          category: null,
          top_k: 256,
        }),
      });
      if (!res.ok) return [];
      const data = await res.json();
      const candidates = (data.candidates ?? []) as RankCandidateCached[];
      rankCache.set(key, candidates);
      return candidates;
    } catch {
      return [];
    } finally {
      inflightRank.delete(key);
    }
  })();

  inflightRank.set(key, promise);
  return promise;
}
