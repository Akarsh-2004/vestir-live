import type { WardrobeItem } from '../wardrobe/types';
import { itemTitle } from '../wardrobe/utils';
import type { Slot } from './slotProfiles';

export interface ComposerItem {
  id: string;
  category: string;
  aligned_url: string;
  image_url?: string;
  name?: string;
}

export interface ClosetIndex {
  byId: Map<string, { slot: Slot; composer: ComposerItem; item: WardrobeItem }>;
  bySlot: Record<Slot, ComposerItem[]>;
}

export function resolveComposerSlot(item: Pick<WardrobeItem, 'garment_type' | 'subtype' | 'composer_category'>): Slot | null {
  const cat = (item.composer_category || item.garment_type || '').toLowerCase();
  if (cat === 'hat' || cat === 'headwear') return 'hat';
  if (cat === 'top' || cat === 'outerwear') return 'top';
  if (cat === 'bottom') return 'bottom';
  if (cat === 'shoes' || cat === 'shoe') return 'shoes';
  const sub = (item.subtype || '').toLowerCase();
  if (sub.includes('hat') || sub.includes('cap') || sub.includes('beanie')) return 'hat';
  if (sub.includes('shoe') || sub.includes('sneaker') || sub.includes('boot') || sub.includes('loafer')) return 'shoes';
  if (sub.includes('pant') || sub.includes('jean') || sub.includes('trouser') || sub.includes('short')) return 'bottom';
  if (sub.includes('shirt') || sub.includes('top') || sub.includes('hoodie') || sub.includes('sweater') || sub.includes('jacket')) return 'top';
  return null;
}

export function toComposerItem(item: WardrobeItem, slot: Slot): ComposerItem {
  return {
    id: item.id,
    category: slot,
    aligned_url: item.aligned_image_path || '',
    image_url: item.image_path,
    name: itemTitle(item),
  };
}

/** Same closet as the wardrobe grid — keyed by id and composer slot. */
export function buildClosetIndex(items: WardrobeItem[]): ClosetIndex {
  const byId = new Map<string, { slot: Slot; composer: ComposerItem; item: WardrobeItem }>();
  const bySlot: Record<Slot, ComposerItem[]> = { hat: [], top: [], bottom: [], shoes: [] };

  for (const item of items) {
    const slot = resolveComposerSlot(item);
    if (!slot) continue;
    const composer = toComposerItem(item, slot);
    byId.set(item.id, { slot, composer, item });
    bySlot[slot].push(composer);
  }

  return { byId, bySlot };
}

export function findComposerItem(
  closet: ClosetIndex,
  id: string,
  preferredSlot?: Slot | null,
): ComposerItem | undefined {
  const hit = closet.byId.get(id);
  if (hit) return hit.composer;
  if (preferredSlot) {
    return closet.bySlot[preferredSlot].find((c) => c.id === id);
  }
  for (const slot of Object.keys(closet.bySlot) as Slot[]) {
    const found = closet.bySlot[slot].find((c) => c.id === id);
    if (found) return found;
  }
  return undefined;
}
