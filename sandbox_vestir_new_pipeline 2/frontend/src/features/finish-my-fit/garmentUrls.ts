import { resolveAssetUrl } from '../../lib/api';
import type { ComposerItem } from './closetIndex';

export function cutoutUrl(item: ComposerItem): string {
  const raw = item.image_url || '';
  if (!raw) return '';
  return resolveAssetUrl(raw);
}

export function alignedUrl(item: ComposerItem): string {
  const raw = item.aligned_url || item.image_url || '';
  if (!raw) return '';
  if (raw.includes('://') || /^[a-zA-Z]:/.test(raw)) {
    const name = raw.split(/[/\\]/).pop() || '';
    return resolveAssetUrl(name ? `data/storage/aligned/${name}` : '');
  }
  return resolveAssetUrl(raw);
}

export function garmentDisplayUrl(item: ComposerItem): string {
  return alignedUrl(item) || cutoutUrl(item);
}
