import { Loader2 } from 'lucide-react';
import { motion } from 'framer-motion';

interface ProcessingStageProps {
  message: string;
}

export function ProcessingStage({ message }: ProcessingStageProps) {
  return (
    <motion.section
      className="addon-processing-panel"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      aria-live="polite"
      aria-busy="true"
    >
      <Loader2 className="spin" />
      <span>{message}</span>
    </motion.section>
  );
}
