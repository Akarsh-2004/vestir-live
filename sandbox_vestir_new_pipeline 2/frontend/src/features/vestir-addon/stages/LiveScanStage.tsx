import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ArrowLeft, Loader2 } from 'lucide-react';
import { GarmentDetailPanel } from './GarmentDetailPanel';
import type {
  GarmentDetails,
  LiveScanDetection,
  LiveScanFrameResult,
  LiveScanSaveResult,
  LiveScanScannedItem,
  LiveScanSelectResult,
  LiveScanStartResult,
  LiveScanTrayResult,
} from '../types';

const FRAME_INTERVAL_MS = 120;
const TAP_SLOP_PX = 18;

/** Map between full video pixels and on-screen coords when video uses object-fit: cover. */
type CoverTransform = {
  scale: number;
  offsetX: number;
  offsetY: number;
};

function getCoverTransform(
  video: HTMLVideoElement,
  displayW: number,
  displayH: number,
): CoverTransform | null {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  if (!vw || !vh || !displayW || !displayH) return null;
  const scale = Math.max(displayW / vw, displayH / vh);
  const renderedW = vw * scale;
  const renderedH = vh * scale;
  return {
    scale,
    offsetX: (displayW - renderedW) / 2,
    offsetY: (displayH - renderedH) / 2,
  };
}

function videoToCanvas(x: number, y: number, t: CoverTransform): [number, number] {
  return [x * t.scale + t.offsetX, y * t.scale + t.offsetY];
}

function canvasToVideo(cx: number, cy: number, t: CoverTransform): [number, number] {
  return [(cx - t.offsetX) / t.scale, (cy - t.offsetY) / t.scale];
}

interface LiveScanStageProps {
  jobId: string;
  scanConfig?: LiveScanStartResult | null;
  onSendFrame: (jobId: string, frameBlob: Blob) => Promise<LiveScanFrameResult>;
  onSelectGarment: (jobId: string, trackId: number, box: number[]) => Promise<LiveScanSelectResult>;
  onSaveGarment: (jobId: string, trackId: number, details: GarmentDetails) => Promise<LiveScanSaveResult>;
  onFetchTray: (jobId: string) => Promise<LiveScanTrayResult>;
  onGarmentSaved: () => void;
  onExit: () => void;
}

// ─── Canvas helpers ───────────────────────────────────────────────────────

function strokeHighlightBox(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  color: string,
  lineWidth: number,
  dash: number[] = [],
) {
  ctx.setLineDash(dash);
  ctx.strokeStyle = 'rgba(0, 0, 0, 0.72)';
  ctx.lineWidth = lineWidth + 4;
  ctx.strokeRect(x, y, w, h);
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.strokeRect(x, y, w, h);
  ctx.setLineDash([]);
}

function fillHighlightBox(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  color: string,
) {
  ctx.fillStyle = color;
  ctx.fillRect(x, y, w, h);
}

function drawPolygonMask(
  ctx: CanvasRenderingContext2D,
  polygon: number[][],
  transform: CoverTransform,
  fillColor: string,
  strokeColor: string,
  lineWidth: number,
) {
  if (!polygon || polygon.length < 3) return false;
  ctx.beginPath();
  const [sx, sy] = videoToCanvas(polygon[0][0], polygon[0][1], transform);
  ctx.moveTo(sx, sy);
  for (let i = 1; i < polygon.length; i++) {
    const [px, py] = videoToCanvas(polygon[i][0], polygon[i][1], transform);
    ctx.lineTo(px, py);
  }
  ctx.closePath();
  ctx.fillStyle = fillColor;
  ctx.fill();
  ctx.strokeStyle = 'rgba(0,0,0,0.6)';
  ctx.lineWidth = lineWidth + 3;
  ctx.stroke();
  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = lineWidth;
  ctx.stroke();
  return true;
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
  strokeColor: string,
  lineWidth: number,
) {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
  ctx.strokeStyle = strokeColor;
  ctx.lineWidth = lineWidth;
  ctx.stroke();
}

function drawDetections(
  canvas: HTMLCanvasElement,
  video: HTMLVideoElement,
  detections: LiveScanDetection[],
  selectingId: number | null,
  savedTrackIds: Set<number>,
  devOverlay: boolean,
) {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const cw = canvas.width;
  const ch = canvas.height;
  const transform = getCoverTransform(video, cw, ch);
  if (!transform) return;

  ctx.clearRect(0, 0, cw, ch);

  if (!devOverlay) {
    return;
  }

  for (const det of detections) {
    const [x1, y1, x2, y2] = det.box;
    const [rx, ry] = videoToCanvas(x1, y1, transform);
    const [rx2, ry2] = videoToCanvas(x2, y2, transform);
    const rw = rx2 - rx;
    const rh = ry2 - ry;

    const qs = det.quality_score ?? det.confidence ?? 0;
    const isSelecting = det.track_id === selectingId;
    const isSaved = savedTrackIds.has(det.track_id);

    ctx.save();

    let strokeColor = '#ffffff';
    let fillColor = 'rgba(255, 255, 255, 0.14)';
    let lineWidth = 3;
    let dash: number[] = [];

    if (isSaved) {
      strokeColor = '#60a5fa';
      fillColor = 'rgba(59, 130, 246, 0.22)';
      lineWidth = 3.5;
    } else if (det.ready_to_capture) {
      strokeColor = '#34d399';
      fillColor = 'rgba(52, 211, 153, 0.28)';
      lineWidth = 4;
    } else if (isSelecting) {
      strokeColor = '#fbbf24';
      fillColor = 'rgba(251, 191, 36, 0.28)';
      lineWidth = 4;
    } else if (qs >= 0.7) {
      strokeColor = '#4ade80';
      fillColor = 'rgba(74, 222, 128, 0.22)';
      lineWidth = 3.5;
    } else if (qs >= 0.4) {
      strokeColor = '#fde047';
      fillColor = 'rgba(253, 224, 71, 0.18)';
      lineWidth = 3;
    } else {
      strokeColor = '#e2e8f0';
      fillColor = 'rgba(226, 232, 240, 0.12)';
      lineWidth = 2.5;
      dash = [7, 5];
    }

    ctx.globalAlpha = isSelecting || isSaved || qs >= 0.4 ? 1 : 0.82;
    drawRoundedRect(ctx, rx, ry, rw, rh, 10, strokeColor, lineWidth);

    if (isSaved) {
      ctx.globalAlpha = 1;
      ctx.fillStyle = 'rgba(37, 99, 235, 0.95)';
      ctx.beginPath();
      ctx.arc(rx + rw - 12, ry + 12, 11, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(rx + rw - 16, ry + 12);
      ctx.lineTo(rx + rw - 11, ry + 17);
      ctx.lineTo(rx + rw - 5, ry + 7);
      ctx.stroke();
    }

    if (!isSelecting) {
      const label = isSaved
        ? 'SAVED'
        : det.ready_to_capture
          ? 'READY'
          : det.class_name.replace(/_/g, ' ').toUpperCase();
      const chipPadX = 8;
      const chipPadY = 5;
      ctx.font = 'bold 12px system-ui, sans-serif';
      const tw = ctx.measureText(label).width;
      const chipW = tw + chipPadX * 2;
      const chipH = 22;
      const chipY = Math.max(4, ry - chipH - 4);

      ctx.globalAlpha = 1;
      ctx.fillStyle = 'rgba(0, 0, 0, 0.78)';
      ctx.beginPath();
      ctx.roundRect(rx, chipY, chipW, chipH, 6);
      ctx.fill();

      const accent =
        isSaved ? '#60a5fa' : qs >= 0.7 ? '#4ade80' : qs >= 0.4 ? '#fde047' : '#cbd5e1';
      ctx.fillStyle = accent;
      ctx.fillRect(rx, chipY, 4, chipH);

      ctx.fillStyle = '#fff';
      ctx.fillText(label, rx + chipPadX + 2, chipY + chipH - chipPadY);
    }

    if (isSelecting) {
      ctx.globalAlpha = 1;
      const cs = Math.min(rw, rh) * 0.22;
      const cornerColor = '#fbbf24';
      const cornerShadow = 'rgba(0, 0, 0, 0.75)';
      const drawCorner = (path: () => void) => {
        ctx.strokeStyle = cornerShadow;
        ctx.lineWidth = 6;
        path();
        ctx.stroke();
        ctx.strokeStyle = cornerColor;
        ctx.lineWidth = 4;
        path();
        ctx.stroke();
      };
      drawCorner(() => {
        ctx.beginPath();
        ctx.moveTo(rx, ry + cs);
        ctx.lineTo(rx, ry);
        ctx.lineTo(rx + cs, ry);
      });
      drawCorner(() => {
        ctx.beginPath();
        ctx.moveTo(rx + rw - cs, ry);
        ctx.lineTo(rx + rw, ry);
        ctx.lineTo(rx + rw, ry + cs);
      });
      drawCorner(() => {
        ctx.beginPath();
        ctx.moveTo(rx, ry + rh - cs);
        ctx.lineTo(rx, ry + rh);
        ctx.lineTo(rx + cs, ry + rh);
      });
      drawCorner(() => {
        ctx.beginPath();
        ctx.moveTo(rx + rw - cs, ry + rh);
        ctx.lineTo(rx + rw, ry + rh);
        ctx.lineTo(rx + rw, ry + rh - cs);
      });
    }

    ctx.restore();
  }
}

function captureFull(video: HTMLVideoElement): Promise<Blob> {
  const c = document.createElement('canvas');
  c.width = video.videoWidth;
  c.height = video.videoHeight;
  const ctx = c.getContext('2d')!;
  ctx.drawImage(video, 0, 0);
  return new Promise((res, rej) =>
    c.toBlob((b) => (b ? res(b) : rej(new Error('encode failed'))), 'image/jpeg', 0.88),
  );
}

// ─── Component ────────────────────────────────────────────────────────────

export function LiveScanStage({
  jobId,
  scanConfig,
  onSendFrame,
  onSelectGarment,
  onSaveGarment,
  onFetchTray,
  onGarmentSaved,
  onExit,
}: LiveScanStageProps) {
  const detectEveryN = scanConfig?.detect_interval ?? 3;
  const captureMode = scanConfig?.capture_mode ?? 'auto';
  const devOverlay = Boolean(scanConfig?.dev_overlay);
  const trayPollMs = scanConfig?.tray_poll_ms ?? 800;
  const tapToCapture = captureMode === 'tap' || captureMode === 'hybrid';
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const loopRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const frameCountRef = useRef(0);
  const latestDetectionsRef = useRef<LiveScanDetection[]>([]);
  const selectingIdRef = useRef<number | null>(null);
  const savedTrackIdsRef = useRef<Set<number>>(new Set());

  const [detections, setDetections] = useState<LiveScanDetection[]>([]);
  const [scannedItems, setScannedItems] = useState<LiveScanScannedItem[]>([]);
  const [savedTrackIds, setSavedTrackIds] = useState<Set<number>>(new Set());
  const [selectingTrackId, setSelectingTrackId] = useState<number | null>(null);
  const [detailData, setDetailData] = useState<LiveScanSelectResult | null>(null);
  const [detailTrackId, setDetailTrackId] = useState<number | null>(null);
  const [saving, setSaving] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [cameraError, setCameraError] = useState<string | null>(null);

  const [frameError, setFrameError] = useState<string | null>(null);
  const [peopleInFrame, setPeopleInFrame] = useState(false);
  const [sceneMode, setSceneMode] = useState<string>('unknown');

  const activeGuidance = useMemo(() => {
    if (detections.length === 0) return null;
    const ready = detections.find((d) => d.ready_to_capture && !savedTrackIds.has(d.track_id));
    if (ready?.guidance_hint) return ready.guidance_hint;
    const best = [...detections].sort((a, b) => (b.quality_score ?? 0) - (a.quality_score ?? 0))[0];
    return best?.guidance_hint || null;
  }, [detections, savedTrackIds]);

  const hasReadyGarment = useMemo(
    () => detections.some((d) => d.ready_to_capture && !savedTrackIds.has(d.track_id)),
    [detections, savedTrackIds],
  );

  // Sync selectingId to ref so canvas draw uses latest value without re-subscribing
  useEffect(() => { selectingIdRef.current = selectingTrackId; }, [selectingTrackId]);
  useEffect(() => { latestDetectionsRef.current = detections; }, [detections]);
  useEffect(() => { savedTrackIdsRef.current = savedTrackIds; }, [savedTrackIds]);

  // Canvas size sync
  const syncCanvas = useCallback(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas) return;
    if (canvas.width !== video.clientWidth || canvas.height !== video.clientHeight) {
      canvas.width = video.clientWidth;
      canvas.height = video.clientHeight;
    }
  }, []);

  // Start camera
  useEffect(() => {
    let mounted = true;
    navigator.mediaDevices
      .getUserMedia({ video: { facingMode: { ideal: 'environment' }, width: { ideal: 1280 } } })
      .then((stream) => {
        if (!mounted) { stream.getTracks().forEach((t) => t.stop()); return; }
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
      })
      .catch((err) => {
        if (mounted) setCameraError(`Camera unavailable: ${err.message}`);
      });
    return () => {
      mounted = false;
      streamRef.current?.getTracks().forEach((t) => t.stop());
    };
  }, []);

  // Tray poll — progressive filmstrip from background processing
  useEffect(() => {
    let active = true;
    const poll = async () => {
      try {
        const tray = await onFetchTray(jobId);
        if (!active) return;
        const items: LiveScanScannedItem[] = (tray.items || [])
          .filter((i) => i.status !== 'rejected')
          .map((i) => ({
            capture_id: i.capture_id,
            track_id: i.track_id,
            thumbnail_b64: i.thumbnail_b64 || '',
            label: i.label || 'Garment',
            status: (i.status === 'saved'
              ? 'saved'
              : i.status === 'review'
                ? 'review'
                : 'processing') as LiveScanScannedItem['status'],
            stage: i.stage,
          }))
          .filter((i) => i.thumbnail_b64 || i.status === 'processing');
        setScannedItems(items);
        const saved = new Set(items.filter((i) => i.status === 'saved').map((i) => i.track_id));
        if (saved.size) setSavedTrackIds(saved);
      } catch {
        /* tray may be empty early in session */
      }
    };
    void poll();
    const id = setInterval(() => void poll(), trayPollMs);
    return () => {
      active = false;
      clearInterval(id);
    };
  }, [jobId, onFetchTray, trayPollMs]);

  // Frame send loop — never blocks on capture/processing
  useEffect(() => {
    let active = true;

    const tick = async () => {
      const video = videoRef.current;
      const canvas = canvasRef.current;
      if (!video || !canvas || !active || video.readyState < 2) {
        if (active) loopRef.current = setTimeout(tick, FRAME_INTERVAL_MS);
        return;
      }

      syncCanvas();
      drawDetections(
        canvas,
        video,
        latestDetectionsRef.current,
        selectingIdRef.current,
        savedTrackIdsRef.current,
        devOverlay,
      );

      frameCountRef.current += 1;
      if (frameCountRef.current % detectEveryN === 0) {
        try {
          const blob = await captureFull(video);
          const result = await onSendFrame(jobId, blob);
          if (active) {
            setDetections(result.detections || []);
            setPeopleInFrame(Boolean(result.people_in_frame));
            setSceneMode(result.scene_mode || 'unknown');
            setFrameError(null);
          }
        } catch (err) {
          if (active) {
            const msg = err instanceof Error ? err.message : 'Frame request failed';
            setFrameError(msg);
          }
        }
      }

      if (active) loopRef.current = setTimeout(tick, FRAME_INTERVAL_MS);
    };

    loopRef.current = setTimeout(tick, FRAME_INTERVAL_MS);
    return () => {
      active = false;
      if (loopRef.current) clearTimeout(loopRef.current);
    };
  }, [jobId, onSendFrame, syncCanvas, detectEveryN, devOverlay]);

  // ─── Tap handler (hybrid/tap mode only) ─────────────────────────────────

  const handleTapAt = useCallback(
    async (clientX: number, clientY: number) => {
      if (!tapToCapture) return;
      if (selectingTrackId !== null || detailData !== null) return;
      const canvas = canvasRef.current;
      const video = videoRef.current;
      if (!canvas || !video) return;

      const rect = canvas.getBoundingClientRect();
      const tapX = clientX - rect.left;
      const tapY = clientY - rect.top;

      const transform = getCoverTransform(video, rect.width, rect.height);
      if (!transform) return;

      const [vx, vy] = canvasToVideo(tapX, tapY, transform);
      const slopVideo = TAP_SLOP_PX / transform.scale;

      let hit: LiveScanDetection | null = null;
      let hitArea = Infinity;
      for (const det of latestDetectionsRef.current) {
        const [x1, y1, x2, y2] = det.box;
        const inX = vx >= x1 - slopVideo && vx <= x2 + slopVideo;
        const inY = vy >= y1 - slopVideo && vy <= y2 + slopVideo;
        if (inX && inY) {
          const area = (x2 - x1) * (y2 - y1);
          if (area < hitArea) { hit = det; hitArea = area; }
        }
      }

      if (!hit) {
        setToast(
          latestDetectionsRef.current.length
            ? 'Tap inside a highlighted box'
            : 'No garments detected yet — point at clothes',
        );
        setTimeout(() => setToast(null), 2200);
        return;
      }

      if (peopleInFrame && !hit.ready_to_capture && (hit.quality_score ?? 0) < 0.55) {
        setToast('Point at hanging clothes on a rack — not walls or mirrors');
        setTimeout(() => setToast(null), 2800);
        return;
      }

      setSelectingTrackId(hit.track_id);
      try {
        const result = await onSelectGarment(jobId, hit.track_id, hit.box);
        const label = `${result.color} ${result.category}`.trim();
        setScannedItems((prev) => {
          const next = prev.filter((i) => i.track_id !== result.track_id);
          next.push({
            track_id: result.track_id,
            thumbnail_b64: result.thumbnail_b64,
            label,
            status: 'identified',
          });
          return next;
        });
        setDetailData(result);
        setDetailTrackId(hit.track_id);
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Could not process garment';
        setToast(msg);
        setTimeout(() => setToast(null), 3500);
      } finally {
        setSelectingTrackId(null);
      }
    },
    [jobId, onSelectGarment, selectingTrackId, detailData, peopleInFrame],
  );

  const handleCanvasPointerDown = useCallback(
    (e: React.PointerEvent<HTMLCanvasElement>) => {
      e.preventDefault();
      e.stopPropagation();
      void handleTapAt(e.clientX, e.clientY);
    },
    [handleTapAt],
  );

  // ─── Save handler ────────────────────────────────────────────────────────

  const handleSave = useCallback(
    async (details: GarmentDetails) => {
      if (detailTrackId === null) return;
      setSaving(true);
      try {
        await onSaveGarment(jobId, detailTrackId, details);
        onGarmentSaved();
        setSavedTrackIds((prev) => new Set(prev).add(detailTrackId));
        setScannedItems((prev) =>
          prev.map((item) =>
            item.track_id === detailTrackId ? { ...item, status: 'saved' as const } : item,
          ),
        );
        setDetailData(null);
        setDetailTrackId(null);
        setToast('Added to wardrobe — keep scanning');
        setTimeout(() => setToast(null), 2500);
      } catch (err) {
        const msg = err instanceof Error ? err.message : 'Save failed';
        setToast(msg);
        setTimeout(() => setToast(null), 3500);
      } finally {
        setSaving(false);
      }
    },
    [jobId, detailTrackId, onSaveGarment, onGarmentSaved],
  );

  const handleDismissPanel = useCallback(() => {
    setDetailData(null);
    setDetailTrackId(null);
  }, []);

  // ─── Render ───────────────────────────────────────────────────────────────

  if (cameraError) {
    return (
      <div className="live-scan-error">
        <p>{cameraError}</p>
        <button className="btn-ghost" onClick={onExit}>Go back</button>
      </div>
    );
  }

  return (
    <div className="live-scan-root">
      {/* Camera viewport */}
      <div className="live-scan-viewport">
        <video
          ref={videoRef}
          className="live-scan-video"
          autoPlay
          playsInline
          muted
        />
        <canvas
          ref={canvasRef}
          className="live-scan-canvas"
          onPointerDown={handleCanvasPointerDown}
        />

        {/* Back button */}
        <button className="live-scan-back-btn" onClick={onExit} aria-label="Exit live scan">
          <ArrowLeft size={20} />
        </button>

        {/* Hint overlay */}
        {detections.length === 0 && (
          <div className="live-scan-hint">
            {frameError
              ? 'Adjust lighting and try again'
              : 'Slowly pan across your closet — hold on each item briefly'}
          </div>
        )}

        {detections.length > 0 && !detailData && (
          <div
            className={`live-scan-hint live-scan-hint--subtle${
              hasReadyGarment ? ' live-scan-hint--ready' : ''
            }`}
          >
            {activeGuidance ||
              (tapToCapture
                ? `${detections.length} garment${detections.length === 1 ? '' : 's'} detected`
                : 'Adding items as you scan…')}
          </div>
        )}

        {selectingTrackId !== null && tapToCapture && (
          <div className="live-scan-selecting-badge">
            <Loader2 size={16} className="spin" />
            <span>Identifying…</span>
          </div>
        )}

        {/* Toast */}
        {toast && (
          <div className={`live-scan-toast${toast.toLowerCase().includes('fail') || toast.toLowerCase().includes('could not') ? ' error' : ''}`}>
            {toast}
          </div>
        )}
      </div>

      {/* Scanned items strip */}
      {scannedItems.length > 0 && (
        <div className="live-scan-scanned-strip">
          <span className="live-scan-scanned-label">Wardrobe</span>
          <div className="live-scan-scanned-row">
            {scannedItems.map((item) => (
              <div
                key={item.capture_id || item.track_id}
                className={`live-scan-scanned-thumb${item.status === 'saved' ? ' saved' : ''}${item.status === 'processing' ? ' processing' : ''}`}
                title={item.label}
              >
                {item.thumbnail_b64 ? (
                  <img src={item.thumbnail_b64} alt={item.label} />
                ) : (
                  <div className="live-scan-scanned-placeholder">
                    <Loader2 size={14} className="spin" />
                  </div>
                )}
                <span className="live-scan-scanned-caption">
                  {item.status === 'saved' ? '✓' : item.status === 'review' ? '…' : '·'}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Garment detail panel */}
      {detailData && (
        <GarmentDetailPanel
          data={detailData}
          saving={saving}
          onSave={handleSave}
          onDismiss={handleDismissPanel}
        />
      )}
    </div>
  );
}
