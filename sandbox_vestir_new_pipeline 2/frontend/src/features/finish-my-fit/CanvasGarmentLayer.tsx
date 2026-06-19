import { memo } from 'react';
import { Lock, Shirt } from 'lucide-react';
import { motion, type PanInfo } from 'framer-motion';
import { SLOT_PROFILES, type Slot } from './slotProfiles';
import { CHEFIC_SPRING } from './motion';

interface CanvasGarmentLayerProps {
  slot: Slot;
  imageUrl: string;
  imageReady: boolean;
  guideColor: string;
  isSelected: boolean;
  isLocked: boolean;
  canDrag: boolean;
  points?: number;
  showScore: boolean;
  boxStyle: React.CSSProperties;
  dragConstraintsRef: React.RefObject<HTMLDivElement | null>;
  onSelect: () => void;
  onDragStart: () => void;
  onDrag: (info: PanInfo) => void;
  onDragEnd: () => void;
  onLockedMoveAttempt: () => void;
}

export const CanvasGarmentLayer = memo(function CanvasGarmentLayer({
  slot,
  imageUrl,
  imageReady,
  guideColor,
  isSelected,
  isLocked,
  canDrag,
  points,
  showScore,
  boxStyle,
  dragConstraintsRef,
  onSelect,
  onDragStart,
  onDrag,
  onDragEnd,
  onLockedMoveAttempt,
}: CanvasGarmentLayerProps) {
  const profile = SLOT_PROFILES[slot];
  const borderW = isSelected ? 4 : 2;

  return (
    <motion.div
      className={`fmf-layer-shell ${isSelected ? 'fmf-layer-shell--selected' : ''}`}
      style={boxStyle}
      drag={canDrag}
      dragMomentum={false}
      dragElastic={0}
      dragConstraints={dragConstraintsRef}
      onDragStart={onDragStart}
      onDrag={(_, info) => onDrag(info)}
      onDragEnd={onDragEnd}
      onPointerDown={(e) => {
        e.stopPropagation();
        onSelect();
        if (canDrag === false && isLocked) onLockedMoveAttempt();
      }}
      initial={{ opacity: 0, scale: 0.92 }}
      animate={{ opacity: imageReady ? 1 : 0, scale: isSelected ? 1.04 : 1 }}
      transition={CHEFIC_SPRING}
    >
      <div
        className="fmf-layer-frame"
        style={{
          borderRadius: profile.radius,
          border: `${borderW}px solid ${guideColor}`,
          boxShadow: `0 0 ${isSelected ? 18 : 10}px ${guideColor}${isSelected ? 'aa' : '55'}`,
        }}
      >
        {imageUrl ? (
          <img
            src={imageUrl}
            alt={`${slot} layer`}
            draggable={false}
            className="fmf-layer-cutout"
            style={{ objectPosition: profile.objectPosition }}
          />
        ) : (
          <div className="fmf-layer-placeholder">
            <Shirt size={22} style={{ opacity: 0.3 }} />
          </div>
        )}
        {isLocked && (
          <span className="fmf-layer-lock-badge" aria-hidden>
            <Lock size={11} />
          </span>
        )}
        {showScore && typeof points === 'number' && (
          <span className="fmf-layer-score" style={{ background: guideColor }}>
            {points}
          </span>
        )}
      </div>
    </motion.div>
  );
});
