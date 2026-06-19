import { useCallback, useEffect, useRef, useState } from 'react';
import { ImagePlus, Loader2, ScanLine } from 'lucide-react';
import { motion } from 'framer-motion';

export type UploadPreviewItem = {
  id: string;
  file: File;
  previewUrl: string;
  status: 'queued' | 'processing' | 'done' | 'error';
};

interface UploadStageProps {
  previews: UploadPreviewItem[];
  onAddFiles: (files: File[]) => void;
  onStartUpload: (file: File) => void;
  onStartLiveScan: () => void;
  loading: boolean;
  activeFileId: string | null;
}

let previewId = 0;
function nextPreviewId() {
  previewId += 1;
  return `preview-${previewId}`;
}

export function createPreviewItems(files: File[]): UploadPreviewItem[] {
  return files.map((file) => ({
    id: nextPreviewId(),
    file,
    previewUrl: URL.createObjectURL(file),
    status: 'queued' as const,
  }));
}

export function UploadStage({
  previews,
  onAddFiles,
  onStartUpload,
  onStartLiveScan,
  loading,
  activeFileId,
}: UploadStageProps) {
  const cameraRef = useRef<HTMLInputElement>(null);
  const libraryRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);

  const ingestFiles = useCallback(
    (fileList: FileList | null) => {
      if (!fileList?.length) return;
      const images = Array.from(fileList).filter((f) => f.type.startsWith('image/'));
      if (images.length) onAddFiles(images);
    },
    [onAddFiles],
  );

  const previewsRef = useRef(previews);
  previewsRef.current = previews;
  useEffect(() => {
    return () => {
      previewsRef.current.forEach((p) => URL.revokeObjectURL(p.previewUrl));
    };
  }, []);

  const hasPreviews = previews.length > 0;
  const nextQueued = previews.find((p) => p.status === 'queued');

  return (
    <motion.section
      className="addon-upload-panel"
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3 }}
      onDragOver={(e) => {
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragOver(false);
        ingestFiles(e.dataTransfer.files);
      }}
    >
      <div>
        <p className="eyebrow">Add items</p>
        <h2 className="text-h2">Add photos</h2>
        <p className="text-body">Choose photos from your library or take a new one.</p>
      </div>

      {hasPreviews && (
        <div className="addon-upload-preview-grid" aria-live="polite">
          {previews.map((item) => (
            <div
              key={item.id}
              className={`addon-upload-preview-card ${item.status} ${
                activeFileId === item.id ? 'active' : ''
              }`}
            >
              <img src={item.previewUrl} alt="" />
              {(item.status === 'processing' || (loading && activeFileId === item.id)) && (
                <div className="addon-upload-preview-overlay">
                  <Loader2 className="spin" size={22} />
                </div>
              )}
              {item.status === 'done' && <span className="addon-upload-preview-badge">Added</span>}
              {item.status === 'error' && (
                <span className="addon-upload-preview-badge error">Try again</span>
              )}
            </div>
          ))}
        </div>
      )}

      <div className={`addon-upload-actions ${dragOver ? 'drag-over' : ''}`}>
        <button
          type="button"
          className="primary-button"
          onClick={() => libraryRef.current?.click()}
          disabled={loading}
        >
          <ImagePlus size={20} />
          {loading ? 'Processing…' : 'Choose from library'}
        </button>
        <button
          type="button"
          className="secondary-button addon-upload-camera-btn"
          onClick={() => cameraRef.current?.click()}
          disabled={loading}
        >
          Take photo
        </button>
        <button
          type="button"
          className="secondary-button addon-live-scan-btn"
          onClick={onStartLiveScan}
          disabled={loading}
        >
          <ScanLine size={18} />
          Scan wardrobe rail
        </button>
      </div>

      <input
        ref={libraryRef}
        type="file"
        accept="image/*"
        multiple
        hidden
        onChange={(e) => {
          ingestFiles(e.target.files);
          e.currentTarget.value = '';
        }}
      />
      <input
        ref={cameraRef}
        type="file"
        accept="image/*"
        capture="environment"
        hidden
        onChange={(e) => {
          ingestFiles(e.target.files);
          e.currentTarget.value = '';
        }}
      />

      {hasPreviews && nextQueued && !loading && (
        <button
          type="button"
          className="primary-button"
          onClick={() => onStartUpload(nextQueued.file)}
        >
          Process {previews.filter((p) => p.status === 'queued').length} photo
          {previews.filter((p) => p.status === 'queued').length === 1 ? '' : 's'}
        </button>
      )}

      <p className="addon-upload-hint text-caption">
        Group photos may ask you to pick a person. Flat-lay and single-person photos work best.
      </p>
    </motion.section>
  );
}
