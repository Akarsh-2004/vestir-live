import { memo } from 'react';
import { resolveAssetUrl } from '../../lib/api';
import type { WardrobeItem } from '../wardrobe/types';
import { itemTitle } from '../wardrobe/utils';
import type { Slot } from './slotProfiles';

export interface DrawerTileEntry {
  item: WardrobeItem;
  points?: number;
  guidance_label?: string;
  guidance_color?: string;
}

interface DrawerCandidateTileProps {
  entry: DrawerTileEntry;
  slot: Slot;
  color: string;
  isPlaced: boolean;
  isCurrent: boolean;
  onPick: () => void;
}

export const DrawerCandidateTile = memo(function DrawerCandidateTile({
  entry,
  slot,
  color,
  isPlaced,
  isCurrent,
  onPick,
}: DrawerCandidateTileProps) {
  const points = typeof entry.points === 'number' ? entry.points : null;

  return (
    <button
      type="button"
      data-candidate-id={entry.item.id}
      data-slot={slot}
      className={`fmf-candidate ${isPlaced ? 'fmf-candidate--placed' : ''} ${
        isCurrent ? 'fmf-candidate--current' : ''
      }`}
      onClick={onPick}
    >
      <div
        className="fmf-candidate-img"
        style={{
          border: `3px solid ${color}`,
          boxShadow: `0 0 12px ${color}66`,
        }}
      >
        <img src={resolveAssetUrl(entry.item.image_path)} alt="" loading="lazy" />
        {points !== null && (
          <span className="fmf-candidate-score" style={{ background: color }}>
            {points}
          </span>
        )}
      </div>
      <span className="fmf-candidate-name">{itemTitle(entry.item)}</span>
      {entry.guidance_label && (
        <span
          className="fmf-candidate-match"
          style={{ color, borderColor: `${color}55`, background: `${color}14` }}
        >
          {entry.guidance_label}
        </span>
      )}
    </button>
  );
});
