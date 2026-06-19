import { CheckCircle2 } from 'lucide-react';
import { motion } from 'framer-motion';

interface CompleteStageProps {
  count: number;
  onOpenWardrobe: () => void;
  onReset: () => void;
}

export function CompleteStage({ count, onOpenWardrobe, onReset }: CompleteStageProps) {
  return (
    <motion.section
      className="addon-complete-panel"
      initial={{ opacity: 0, scale: 0.98 }}
      animate={{ opacity: 1, scale: 1 }}
    >
      <CheckCircle2 size={40} color="var(--success)" strokeWidth={1.5} />
      <div className="addon-complete-copy">
        <strong>Wardrobe updated</strong>
        <span>
          {count} item{count === 1 ? '' : 's'} added to your wardrobe.
        </span>
      </div>
      <button type="button" className="primary-button" onClick={onOpenWardrobe}>
        View wardrobe
      </button>
      <button type="button" className="secondary-button" onClick={onReset}>
        Add another photo
      </button>
    </motion.section>
  );
}
