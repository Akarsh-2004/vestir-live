import { useEffect, useState } from 'react';
import { Check, Shirt } from 'lucide-react';
import { motion } from 'framer-motion';
import type { GarmentCard } from '../types';
import { labelDisplay, resolveAssetUrl } from '../hooks/useVestirAddon';

interface GarmentReviewStageProps {
  garments: GarmentCard[];
  onConfirm: (selectedIds: string[]) => void;
  onReparse: (partId: string) => void;
  reparsingPartId: string | null;
  loading: boolean;
}

export function GarmentReviewStage({
  garments,
  onConfirm,
  onReparse,
  reparsingPartId,
  loading,
}: GarmentReviewStageProps) {
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [hasInteracted, setHasInteracted] = useState(false);

  useEffect(() => {
    setSelected((prev) => {
      if (!hasInteracted) {
        return new Set(garments.filter((g) => g.selected !== false).map((g) => g.part_id));
      }
      const garmentIds = new Set(garments.map((g) => g.part_id));
      return new Set([...prev].filter((id) => garmentIds.has(id)));
    });
  }, [garments, hasInteracted]);

  const toggle = (partId: string) => {
    setHasInteracted(true);
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(partId)) next.delete(partId);
      else next.add(partId);
      return next;
    });
  };

  return (
    <>
      <motion.section
        className="addon-review-stage"
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
      >
        <div className="addon-stage-header section-heading">
          <div>
            <p className="eyebrow">Review</p>
            <h3>Select garments to save</h3>
          </div>
          <span className="pill">{selected.size}</span>
        </div>

        {!garments.length ? (
          <section className="empty-state">
            <Shirt size={32} strokeWidth={1.5} />
            <h3>No garments detected</h3>
            <p>Try another photo with a clearer view of clothing.</p>
          </section>
        ) : (
          <div className="addon-garment-grid">
            {garments.map((garment) => {
              const isOn = selected.has(garment.part_id);
              const isReparsing = reparsingPartId === garment.part_id;
              const title = labelDisplay(garment.display_name || garment.garment_type);
              const conf = (garment.confidence_label || '').toLowerCase();
              const confText =
                conf === 'high' ? 'High confidence' : conf === 'medium' ? 'Likely match' : conf === 'low' ? 'Needs review' : '';
              const reasons = garment.classification_reasons ?? [];
              const displayReason =
                reasons.find((r) => r.startsWith('Gemini review')) ?? reasons[0];
              return (
                <motion.div
                  key={garment.part_id}
                  className={`addon-garment-card ${isOn ? 'selected' : ''}`}
                  whileTap={{ scale: 0.97 }}
                >
                  <button
                    type="button"
                    className="addon-garment-toggle"
                    onClick={() => toggle(garment.part_id)}
                    aria-pressed={isOn}
                  >
                    <img src={resolveAssetUrl(garment.preview_url)} alt={garment.label} />
                  </button>
                  <div className="addon-garment-meta">
                    <strong>{title}</strong>
                    {confText && (
                      <span className={`addon-confidence-chip ${conf || 'unknown'}`}>{confText}</span>
                    )}
                    {garment.label && labelDisplay(garment.label) !== title && (
                      <span>{labelDisplay(garment.label)}</span>
                    )}
                    {displayReason && <span className="addon-garment-reason">{displayReason}</span>}
                  </div>
                  <button
                    type="button"
                    className="secondary-button addon-reparse-btn"
                    disabled={loading}
                    onClick={() => onReparse(garment.part_id)}
                  >
                    {isReparsing ? 'Re-analyzing…' : 'Re-analyze'}
                  </button>
                </motion.div>
              );
            })}
          </div>
        )}
      </motion.section>

      {garments.length > 0 && (
        <div className="addon-review-footer">
          <button
            type="button"
            className="primary-button"
            disabled={loading || selected.size === 0}
            onClick={() => onConfirm([...selected])}
          >
            <Check size={18} />
            {loading ? 'Saving…' : `Add ${selected.size} to wardrobe`}
          </button>
        </div>
      )}
    </>
  );
}
