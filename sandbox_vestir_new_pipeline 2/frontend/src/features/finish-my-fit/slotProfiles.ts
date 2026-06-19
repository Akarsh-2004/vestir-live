import type { CSSProperties } from 'react';

export type Slot = 'hat' | 'top' | 'bottom' | 'shoes';

export const SLOT_ORDER: Slot[] = ['hat', 'top', 'bottom', 'shoes'];

export const SLOT_LABELS: Record<Slot, string> = {
  hat: 'Hat',
  top: 'Top',
  bottom: 'Bottom',
  shoes: 'Shoes',
};

export interface SlotProfile {
  yCenter: number;
  widthRatio: number;
  aspectRatio: number;
  zIndex: number;
  radius: number;
  objectPosition: string;
}

/** Fractional anchor boxes — normalized per viewport, aspect-locked (no stretch). */
export const SLOT_PROFILES: Record<Slot, SlotProfile> = {
  hat: {
    yCenter: 0.08,
    widthRatio: 0.28,
    aspectRatio: 1.1,
    zIndex: 40,
    radius: 18,
    objectPosition: 'center center',
  },
  top: {
    yCenter: 0.32,
    widthRatio: 0.52,
    aspectRatio: 1.15,
    zIndex: 30,
    radius: 28,
    objectPosition: 'center center',
  },
  bottom: {
    yCenter: 0.62,
    widthRatio: 0.46,
    aspectRatio: 1.4,
    zIndex: 20,
    radius: 24,
    objectPosition: 'center center',
  },
  shoes: {
    yCenter: 0.88,
    widthRatio: 0.38,
    aspectRatio: 0.65,
    zIndex: 10,
    radius: 22,
    objectPosition: 'center bottom',
  },
};

export function computeLayerBox(
  slot: Slot,
  canvasWidth: number,
  canvasHeight: number,
  offset: { x: number; y: number } = { x: 0, y: 0 },
  sizeScale = 1,
  zBoost = 0,
): CSSProperties {
  const p = SLOT_PROFILES[slot];
  const scale = Math.max(0.45, Math.min(1.75, sizeScale));

  if (canvasWidth <= 0 || canvasHeight <= 0) {
    return {
      position: 'absolute',
      left: '50%',
      top: `${p.yCenter * 100}%`,
      width: `${p.widthRatio * 100 * scale}%`,
      aspectRatio: `${p.aspectRatio}`,
      transform: 'translate(-50%, -50%)',
      zIndex: p.zIndex + zBoost,
    };
  }

  const width = canvasWidth * p.widthRatio * scale;
  const height = width / p.aspectRatio;
  const left = (canvasWidth - width) / 2 + offset.x;
  const top = canvasHeight * p.yCenter - height / 2 + offset.y;

  return {
    position: 'absolute',
    left,
    top,
    width,
    height,
    zIndex: p.zIndex + zBoost,
  };
}
