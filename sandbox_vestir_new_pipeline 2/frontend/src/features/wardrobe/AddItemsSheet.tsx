import { useRef } from 'react';
import { Camera, Image, ScanLine } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';

interface AddItemsSheetProps {
  open: boolean;
  onClose: () => void;
  onFilesSelected: (files: File[]) => void;
  onStartLiveScan?: () => void;
}

export function AddItemsSheet({ open, onClose, onFilesSelected, onStartLiveScan }: AddItemsSheetProps) {
  const cameraRef = useRef<HTMLInputElement>(null);
  const libraryRef = useRef<HTMLInputElement>(null);

  const handleFiles = (fileList: FileList | null) => {
    if (!fileList?.length) return;
    const images = Array.from(fileList).filter((f) => f.type.startsWith('image/'));
    if (!images.length) return;
    onFilesSelected(images);
    onClose();
  };

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          className="sheet-scrim"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          onClick={onClose}
        >
          <motion.div
            className="sheet"
            initial={{ y: '100%' }}
            animate={{ y: 0 }}
            exit={{ y: '100%' }}
            transition={{ type: 'spring', damping: 25, stiffness: 300 }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="sheet-handle" />
            <h3 className="sheet-title">Add items</h3>
            <button
              type="button"
              className="sheet-option"
              onClick={() => cameraRef.current?.click()}
            >
              <span className="sheet-icon">
                <Camera size={20} />
              </span>
              <span>
                <strong>Camera</strong>
                <small>Take a photo of your items</small>
              </span>
            </button>
            <button
              type="button"
              className="sheet-option"
              onClick={() => libraryRef.current?.click()}
            >
              <span className="sheet-icon">
                <Image size={20} />
              </span>
              <span>
                <strong>Photo library</strong>
                <small>Choose one or more photos</small>
              </span>
            </button>
            {onStartLiveScan && (
              <button
                type="button"
                className="sheet-option sheet-option--live"
                onClick={() => {
                  onStartLiveScan();
                  onClose();
                }}
              >
                <span className="sheet-icon">
                  <ScanLine size={20} />
                </span>
                <span>
                  <strong>Live scan</strong>
                  <small>Point camera at clothes and tap to add</small>
                </span>
              </button>
            )}

            <input
              ref={cameraRef}
              type="file"
              accept="image/*"
              capture="environment"
              hidden
              onChange={(e) => {
                handleFiles(e.target.files);
                e.currentTarget.value = '';
              }}
            />
            <input
              ref={libraryRef}
              type="file"
              accept="image/*"
              multiple
              hidden
              onChange={(e) => {
                handleFiles(e.target.files);
                e.currentTarget.value = '';
              }}
            />
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
