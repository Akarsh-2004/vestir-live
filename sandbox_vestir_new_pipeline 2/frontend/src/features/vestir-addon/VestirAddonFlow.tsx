import { useCallback, useEffect, useRef, useState } from 'react';
import { CircleDot } from 'lucide-react';
import { useVestirAddon } from './hooks/useVestirAddon';
import type { AddonStep, GarmentCard, LiveScanStartResult, UploadResult } from './types';
import {
  UploadStage,
  createPreviewItems,
  type UploadPreviewItem,
} from './stages/UploadStage';
import { PersonSelectStage } from './stages/PersonSelectStage';
import { ProcessingStage } from './stages/ProcessingStage';
import { GarmentReviewStage } from './stages/GarmentReviewStage';
import { CompleteStage } from './stages/CompleteStage';
import { LiveScanStage } from './stages/LiveScanStage';
import './vestir-addon.css';

interface VestirAddonFlowProps {
  wardrobeId?: string;
  initialFiles?: File[];
  autoStartLiveScan?: boolean;
  onComplete: () => void;
  onOpenWardrobe: () => void;
}

function stepFromStatus(status: string): AddonStep {
  if (status === 'requires_selection') return 'person';
  if (status === 'requires_garment_review') return 'review';
  if (status === 'parsing' || status === 'enriching' || status === 'queued') {
    return 'processing';
  }
  if (status === 'completed') return 'complete';
  return 'upload';
}

export function VestirAddonFlow({
  wardrobeId,
  initialFiles = [],
  autoStartLiveScan = false,
  onComplete,
  onOpenWardrobe,
}: VestirAddonFlowProps) {
  const {
    upload,
    selectPerson,
    confirmGarments,
    reparsePart,
    startLiveScan,
    sendLiveFrame,
    selectGarment,
    saveGarment,
    fetchLiveScanTray,
    closeLiveScan,
    loading,
    error,
    setError,
  } = useVestirAddon(wardrobeId);
  const [step, setStep] = useState<AddonStep>('upload');
  const [jobId, setJobId] = useState<string | null>(null);
  const [liveScanConfig, setLiveScanConfig] = useState<LiveScanStartResult | null>(null);
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [dimensions, setDimensions] = useState({ width: 1, height: 1 });
  const [people, setPeople] = useState<UploadResult['people']>([]);
  const [garments, setGarments] = useState<GarmentCard[]>([]);
  const [ingestedCount, setIngestedCount] = useState(0);
  const [statusMessage, setStatusMessage] = useState('Ready to add photos.');
  const [reparsingPartId, setReparsingPartId] = useState<string | null>(null);
  const [previews, setPreviews] = useState<UploadPreviewItem[]>([]);
  const [activeFileId, setActiveFileId] = useState<string | null>(null);
  const autoStartedRef = useRef(false);
  const liveScanStartedRef = useRef(false);
  const fileIdByRef = useRef<Map<File, string>>(new Map());

  const updatePreviewStatus = useCallback((id: string, status: UploadPreviewItem['status']) => {
    setPreviews((prev) => prev.map((p) => (p.id === id ? { ...p, status } : p)));
  }, []);

  const applyUploadResult = useCallback((data: UploadResult) => {
    setJobId(data.job_id);
    if (data.image_url) setImageUrl(data.image_url);
    if (data.width && data.height) setDimensions({ width: data.width, height: data.height });
    if (data.people) setPeople(data.people);
    if (data.garments?.length) setGarments(data.garments);
    const next = stepFromStatus(data.status);
    setStep(next);
    if (next === 'person') {
      setStatusMessage('Tap the person whose clothes you want to add.');
    } else if (next === 'review') {
      setStatusMessage('Choose which pieces to save.');
    } else if (next === 'processing') {
      setStatusMessage('Preparing your items…');
    }
  }, []);

  const registerFiles = useCallback((files: File[]) => {
    const items = createPreviewItems(files);
    files.forEach((file, i) => fileIdByRef.current.set(file, items[i].id));
    setPreviews((prev) => [...prev, ...items]);
    return items;
  }, []);

  const startUpload = useCallback(
    async (file: File, previewId?: string) => {
      const id = previewId ?? fileIdByRef.current.get(file) ?? null;
      setError(null);
      if (id) {
        setActiveFileId(id);
        updatePreviewStatus(id, 'processing');
      }
      setStep('processing');
      setStatusMessage('Adding to your wardrobe…');
      try {
        const data = await upload(file);
        if (id) updatePreviewStatus(id, 'done');
        applyUploadResult(data);
      } catch {
        if (id) updatePreviewStatus(id, 'error');
        setStep('upload');
        setStatusMessage('Ready to add photos.');
      } finally {
        setActiveFileId(null);
      }
    },
    [upload, setError, updatePreviewStatus, applyUploadResult],
  );

  useEffect(() => {
    if (!initialFiles.length || autoStartedRef.current || autoStartLiveScan) return;
    autoStartedRef.current = true;
    const items = registerFiles(initialFiles);
    if (items[0]) {
      void startUpload(items[0].file, items[0].id);
    }
  }, [initialFiles, registerFiles, startUpload]);

  const handleAddFiles = useCallback(
    (files: File[]) => {
      const items = registerFiles(files);
      const hasActiveJob = step !== 'upload' && step !== 'complete';
      if (!hasActiveJob && !loading && items[0]) {
        void startUpload(items[0].file, items[0].id);
      }
    },
    [registerFiles, step, loading, startUpload],
  );

  const handleStartLiveScan = useCallback(async () => {
    setError(null);
    setStatusMessage('Starting live scan…');
    try {
      const result = await startLiveScan();
      setJobId(result.job_id);
      setLiveScanConfig(result);
      setStep('live-scan');
      setStatusMessage('Slowly pan across your closet — we’ll add items automatically.');
    } catch {
      setStatusMessage('Ready to add photos.');
    }
  }, [setError, startLiveScan]);

  useEffect(() => {
    if (!autoStartLiveScan || liveScanStartedRef.current) return;
    liveScanStartedRef.current = true;
    void handleStartLiveScan();
  }, [autoStartLiveScan, handleStartLiveScan]);

  const handleLiveScanGarmentSaved = useCallback(() => {
    setIngestedCount((c) => c + 1);
    setStatusMessage('Garment saved — tap another to keep scanning.');
  }, []);

  const handleLiveScanExit = useCallback(() => {
    if (jobId) {
      void closeLiveScan(jobId).catch(() => undefined);
    }
    setLiveScanConfig(null);
    setStep('upload');
    setJobId(null);
    setStatusMessage('Ready to add photos.');
  }, [jobId, closeLiveScan]);

  const handlePersonSelect = async (clickX: number, clickY: number) => {
    if (!jobId) return;
    setStep('processing');
    setStatusMessage('Preparing garments…');
    try {
      const data = await selectPerson(jobId, clickX, clickY);
      applyUploadResult({ ...data, job_id: jobId, image_url: imageUrl || undefined });
    } catch {
      setStep('person');
      setStatusMessage('Tap the person whose clothes you want to add.');
    }
  };

  const handleConfirm = async (selectedIds: string[]) => {
    if (!jobId) return;
    setStep('processing');
    setStatusMessage('Saving to your wardrobe…');
    try {
      const result = await confirmGarments(jobId, selectedIds);
      setIngestedCount((c) => c + result.ingested_item_ids.length);
      const nextQueued = previews.find((p) => p.status === 'queued');
      if (nextQueued) {
        setStep('upload');
        setStatusMessage('Ready to add photos.');
        setJobId(null);
        setGarments([]);
        onComplete();
        void startUpload(nextQueued.file, nextQueued.id);
        return;
      }
      setStep('complete');
      setStatusMessage('Done.');
      onComplete();
    } catch {
      setStep('review');
      setStatusMessage('Choose which pieces to save.');
    }
  };

  const handleReparse = useCallback(async (partId: string) => {
    if (!jobId) return;
    setReparsingPartId(partId);
    try {
      const result = await reparsePart(jobId, partId);
      if (result.garment) {
        setGarments((prev) => prev.map((item) => (item.part_id === partId ? result.garment : item)));
      }
    } finally {
      setReparsingPartId(null);
    }
  }, [jobId, reparsePart]);

  const reset = () => {
    setStep('upload');
    setJobId(null);
    setImageUrl(null);
    setPeople([]);
    setGarments([]);
    setIngestedCount(0);
    setStatusMessage('Ready to add photos.');
    setError(null);
    setPreviews([]);
    setActiveFileId(null);
    fileIdByRef.current.clear();
    autoStartedRef.current = false;
  };

  return (
    <div className="vestir-addon-flow">
      {error && (
        <section className="addon-error" role="alert">
          <CircleDot size={18} />
          <span>{error}</span>
        </section>
      )}

      {(step === 'upload' || (step === 'processing' && !jobId)) && (
        <UploadStage
          previews={previews}
          onAddFiles={handleAddFiles}
          onStartUpload={(file) => void startUpload(file)}
          onStartLiveScan={() => void handleStartLiveScan()}
          loading={loading}
          activeFileId={activeFileId}
        />
      )}

      {step === 'live-scan' && jobId && (
        <LiveScanStage
          jobId={jobId}
          scanConfig={liveScanConfig}
          onSendFrame={sendLiveFrame}
          onSelectGarment={selectGarment}
          onSaveGarment={saveGarment}
          onFetchTray={fetchLiveScanTray}
          onGarmentSaved={handleLiveScanGarmentSaved}
          onExit={handleLiveScanExit}
        />
      )}

      {step === 'person' && imageUrl && people && (
        <PersonSelectStage
          imageUrl={imageUrl}
          width={dimensions.width}
          height={dimensions.height}
          people={people}
          onSelect={handlePersonSelect}
          loading={loading}
        />
      )}

      {step === 'processing' && jobId && <ProcessingStage message={statusMessage} />}

      {step === 'review' && (
        <GarmentReviewStage
          garments={garments}
          onConfirm={handleConfirm}
          onReparse={handleReparse}
          loading={loading}
          reparsingPartId={reparsingPartId}
        />
      )}

      {step === 'complete' && (
        <CompleteStage
          count={ingestedCount}
          onOpenWardrobe={onOpenWardrobe}
          onReset={reset}
        />
      )}

      {step === 'person' && (
        <p className="addon-status-line text-caption">{statusMessage}</p>
      )}
    </div>
  );
}
