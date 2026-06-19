import type { WardrobeItem } from './types';

export type HandoffCategory = 'All' | 'Tops' | 'Bottoms' | 'Outerwear' | 'Shoes' | 'Accessories';

export const HANDOFF_CATEGORIES: HandoffCategory[] = [
  'All',
  'Tops',
  'Bottoms',
  'Outerwear',
  'Shoes',
  'Accessories',
];

export { resolveAssetUrl } from '../../lib/api';

/** Prefer crop thumbnail; fall back to aligned composer PNG when crop is missing. */
export function itemDisplayImagePath(item: Pick<WardrobeItem, 'image_path' | 'aligned_image_path'>): string {
  return item.image_path || item.aligned_image_path || '';
}

const TOP_WORDS = ['shirt', 'sweater', 'tee', 'blouse', 'hoodie', 'top'];
const BOTTOM_WORDS = ['jean', 'trouser', 'pant', 'short', 'skirt'];

function subtypeFamily(subtype: string): 'top' | 'bottom' | null {
  const sub = subtype.toLowerCase();
  if (BOTTOM_WORDS.some((w) => sub.includes(w))) return 'bottom';
  if (TOP_WORDS.some((w) => sub.includes(w))) return 'top';
  return null;
}

/** Correct display when stored subtype disagrees with garment_type (legacy bad ingests). */
export function itemDisplayType(item: Pick<WardrobeItem, 'subtype' | 'garment_type' | 'tags' | 'colors'>): string {
  const subtype = (item.subtype || '').trim();
  const gt = (item.garment_type || '').toLowerCase();
  const family = subtype ? subtypeFamily(subtype) : null;

  if (gt === 'bottom' && family === 'top') {
    const color = (colorNameFromItem(item as WardrobeItem, 0) || 'black').toLowerCase();
    const jeans = item.tags?.some((t) => t.toLowerCase().includes('jean'));
    return `${color} ${jeans ? 'jeans' : 'trousers'}`;
  }
  if (gt === 'top' && family === 'bottom') {
    const color = (colorNameFromItem(item as WardrobeItem, 0) || '').toLowerCase();
    return color ? `${color} shirt` : 'shirt';
  }
  return subtype || item.garment_type || 'Wardrobe item';
}

export const itemTitle = (item: Pick<WardrobeItem, 'brand' | 'subtype' | 'garment_type' | 'material' | 'tags' | 'colors'>) => {
  const label = itemDisplayType(item);
  const brand = item.brand && item.brand !== 'Unknown' ? item.brand : null;
  if (brand && label) return `${brand} ${label}`;
  if (label) return label;
  return 'Wardrobe item';
};

export const itemCaption = (item: WardrobeItem) => {
  const color = item.colors?.[0];
  if (color?.rgb?.length === 3) {
    return item.material || item.style || 'Tagged';
  }
  return item.material || item.style || item.pattern || 'Vestir';
};

const COLOR_WORDS = new Set([
  'black', 'white', 'grey', 'gray', 'navy', 'blue', 'red', 'green', 'brown',
  'beige', 'pink', 'orange', 'yellow', 'purple', 'neutral',
]);

function colorNameFromRgb(rgb: number[]): string | null {
  if (!rgb || rgb.length < 3) return null;
  const [r, g, b] = rgb;
  if (r < 70 && g < 70 && b < 80 && Math.max(r, g, b) - Math.min(r, g, b) < 55) return 'Black';
  if (r > 200 && g > 200 && b > 200) return 'White';
  if (Math.abs(r - g) < 20 && Math.abs(g - b) < 20) return 'Grey';
  if (b > r + 28 && b > g + 18 && Math.max(r, g, b) >= 80) return 'Blue';
  return null;
}

function colorNameFromItem(item: WardrobeItem, index = 0): string | null {
  const rgb = item.colors?.[index]?.rgb;
  const fromPalette = rgb ? colorNameFromRgb(rgb) : null;
  if (fromPalette) return fromPalette;

  const subtype = (item.subtype || '').toLowerCase();
  for (const word of COLOR_WORDS) {
    if (subtype.startsWith(`${word} `)) {
      return word.charAt(0).toUpperCase() + word.slice(1);
    }
  }

  const fromTag = item.tags?.find((t) => COLOR_WORDS.has(t.toLowerCase()));
  if (fromTag) return fromTag.charAt(0).toUpperCase() + fromTag.slice(1);

  if (rgb && rgb.length >= 3) return `RGB ${rgb.join(', ')}`;
  return null;
}

export const primaryColorLabel = (item: WardrobeItem) => colorNameFromItem(item, 0) || item.style || '—';

export const secondaryColorLabel = (item: WardrobeItem) => colorNameFromItem(item, 1) || '—';

/** Pipeline / parser metadata — never show in the Tags UI. */
const INTERNAL_TAG_PREFIXES = [
  'preview_confidence:',
  'preview_subtype:',
  'source:',
  'meta:',
  'parse:',
  'category:',
  'color:',
];

function isInternalTag(tag: string): boolean {
  const lower = tag.toLowerCase().trim();
  if (!lower) return true;
  if (lower.startsWith('layer-')) return true;
  return INTERNAL_TAG_PREFIXES.some((prefix) => lower.startsWith(prefix));
}

function normalizeTagToken(value: string): string {
  return value.toLowerCase().replace(/[^a-z0-9]/g, '');
}

/** Hide parser metadata and fields already shown as Type / colour. */
export function userFacingTags(
  tags: string[] | undefined,
  item?: Pick<WardrobeItem, 'subtype' | 'garment_type'>,
): string[] {
  if (!tags?.length) return [];

  const subtypeToken = normalizeTagToken(item?.subtype || '');
  const garmentToken = normalizeTagToken(item?.garment_type || '');

  return tags.filter((tag) => {
    if (isInternalTag(tag)) return false;

    const token = normalizeTagToken(tag);
    if (!token) return false;
    if (token === subtypeToken || token === garmentToken) return false;
    if (subtypeToken && subtypeToken.includes(token) && token.length >= 4) return false;

    return true;
  });
}

export function itemMatchesCategory(item: WardrobeItem, category: HandoffCategory): boolean {
  if (category === 'All') return true;
  const gt = (item.garment_type || '').toLowerCase();
  const sub = (item.subtype || '').toLowerCase();
  switch (category) {
    case 'Tops':
      return gt === 'top' || gt === 'dress' || sub.includes('shirt') || sub.includes('tee');
    case 'Bottoms':
      return gt === 'bottom' || sub.includes('pant') || sub.includes('jean') || sub.includes('trouser');
    case 'Outerwear':
      return gt === 'outerwear' || sub.includes('jacket') || sub.includes('coat');
    case 'Shoes':
      return gt === 'shoes' || sub.includes('shoe') || sub.includes('sneaker') || sub.includes('boot');
    case 'Accessories':
      return (
        gt === 'accessory' ||
        gt === 'hat' ||
        sub.includes('bag') ||
        sub.includes('hat') ||
        sub.includes('belt')
      );
    default:
      return true;
  }
}
