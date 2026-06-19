import { useCallback, useState } from 'react';
import { apiFetch, getBackendUrl } from '../../../lib/api';
import type {
  ConfirmResult,
  GarmentCard,
  GarmentDetails,
  LiveScanFrameResult,
  LiveScanSaveResult,
  LiveScanSelectResult,
  LiveScanStartResult,
  LiveScanTrayResult,
  ReparsePartResult,
  UploadResult,
} from '../types';

export { resolveAssetUrl } from '../../../lib/api';

const PARSE_POLL_MS = 1500;
const PARSE_POLL_MAX_MS = 600_000;

function uploadErrorMessage(res: Response, fallback: string, body?: { detail?: unknown }): string {
  const detail = body?.detail;
  if (typeof detail === 'string' && detail.trim()) return detail;
  if (Array.isArray(detail) && detail.length) {
    const first = detail[0] as { msg?: string };
    if (first?.msg) return first.msg;
  }
  if (res.status === 401) {
    const detailStr = typeof detail === 'string' ? detail.toLowerCase() : '';
    if (detailStr.includes('invalid') || detailStr.includes('expired')) {
      return 'Your sign-in expired. Open Settings → sign out → sign in again, then retry.';
    }
    return 'Sign in required. Open Settings, confirm you are signed in, then try again.';
  }
  if (res.status === 403) {
    return 'An active subscription is required. Check your Vestir Pro status and try again.';
  }
  if (res.status === 502 || res.status === 504) {
    return 'The server is busy processing your photo. Wait a moment and try again.';
  }
  if (res.status === 503) {
    return 'The server is still starting or billing is not configured. Wait a moment and try again.';
  }
  return `${fallback} (HTTP ${res.status}). API: ${getBackendUrl()}`;
}

async function parseAddonResponse<T>(res: Response, fallback: string): Promise<T> {
  let body: { detail?: unknown } | null = null;
  try {
    body = (await res.json()) as { detail?: unknown };
  } catch {
    if (!res.ok) {
      throw new Error(uploadErrorMessage(res, fallback));
    }
    throw new Error(`${fallback}: invalid JSON from server`);
  }
  if (!res.ok) {
    throw new Error(uploadErrorMessage(res, fallback, body ?? undefined));
  }
  return body as T;
}

async function pollJobUntilSettled(
  pollJob: (jobId: string) => Promise<Record<string, unknown> | null>,
  jobId: string,
  seed: UploadResult,
): Promise<UploadResult> {
  const deadline = Date.now() + PARSE_POLL_MAX_MS;
  let pollMisses = 0;
  while (Date.now() < deadline) {
    const job = await pollJob(jobId);
    if (!job) {
      pollMisses += 1;
      if (pollMisses >= 12) {
        throw new Error(
          `Lost contact with the API while processing (${getBackendUrl()}). `
          + 'The server may be busy — wait a minute and upload again.',
        );
      }
      await new Promise((r) => setTimeout(r, PARSE_POLL_MS));
      continue;
    }
    pollMisses = 0;
    const status = String(job.status ?? '');
    if (status === 'failed') {
      throw new Error(String(job.error ?? 'Could not process this photo. Try another image.'));
    }
    if (
      status === 'requires_garment_review' ||
      status === 'requires_selection' ||
      status === 'completed'
    ) {
      return {
        ...seed,
        status: status as UploadResult['status'],
        garments: (job.garments as GarmentCard[] | undefined) ?? seed.garments,
        people: (job.people as UploadResult['people']) ?? seed.people,
        image_url: (job.image_url as string | undefined) ?? seed.image_url,
        cutout_url: (job.cutout_url as string | undefined) ?? seed.cutout_url,
        width: (job.width as number | undefined) ?? seed.width,
        height: (job.height as number | undefined) ?? seed.height,
      };
    }
    await new Promise((r) => setTimeout(r, PARSE_POLL_MS));
  }
  throw new Error(`Processing timed out. Confirm the API is up at ${getBackendUrl()}`);
}

export function useVestirAddon(wardrobeId?: string) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const pollJob = useCallback(async (jobId: string) => {
    const retryable = new Set([502, 503, 504]);
    for (let attempt = 0; attempt < 4; attempt++) {
      try {
        const res = await apiFetch(`/api/vestir-addon/job/${jobId}`);
        if (res.status === 404) return null;
        if (res.ok) return res.json();
        if (retryable.has(res.status) && attempt < 3) {
          await new Promise((r) => setTimeout(r, 1200 * (attempt + 1)));
          continue;
        }
        return null;
      } catch {
        if (attempt < 3) {
          await new Promise((r) => setTimeout(r, 1200 * (attempt + 1)));
          continue;
        }
        return null;
      }
    }
    return null;
  }, []);

  const upload = useCallback(async (file: File) => {
    setLoading(true);
    setError(null);
    const form = new FormData();
    form.append('file', file, file.name || 'photo.jpg');
    if (wardrobeId) form.append('wardrobe_id', wardrobeId);
    try {
      const res = await apiFetch('/api/vestir-addon/upload', { method: 'POST', body: form });
      const data = await parseAddonResponse<UploadResult>(res, 'Upload failed');
      if (data.status === 'parsing' || data.status === 'queued') {
        return pollJobUntilSettled(pollJob, data.job_id, data);
      }
      return data;
    } catch (err) {
      const message =
        err instanceof TypeError && /fetch|network/i.test(err.message)
          ? import.meta.env.DEV
            ? `Could not reach the API (proxy → ${getBackendUrl()}). Restart the dev server after changing .env, then try again.`
            : `Could not reach the server at ${getBackendUrl()}. Check your connection and try again.`
          : err instanceof Error
            ? err.message
            : 'Upload failed';
      setError(message);
      throw err;
    } finally {
      setLoading(false);
    }
  }, [pollJob, wardrobeId]);

  const selectPerson = useCallback(
    async (jobId: string, clickX: number, clickY: number): Promise<UploadResult> => {
      setLoading(true);
      setError(null);
      try {
        const res = await apiFetch('/api/vestir-addon/select-person', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ job_id: jobId, click_x: clickX, click_y: clickY }),
        });
        const data = await parseAddonResponse<UploadResult>(res, 'Person selection failed');
        const seed: UploadResult = {
          job_id: data.job_id,
          status: data.status,
          garments: data.garments,
          cutout_url: data.cutout_url,
        };
        if (data.status === 'parsing') {
          return pollJobUntilSettled(pollJob, jobId, seed);
        }
        return data;
      } catch (err) {
        const message = err instanceof Error ? err.message : 'Selection failed';
        setError(message);
        throw err;
      } finally {
        setLoading(false);
      }
    },
    [pollJob],
  );

  const confirmGarments = useCallback(
    async (jobId: string, selectedPartIds: string[]): Promise<ConfirmResult> => {
      setLoading(true);
      setError(null);
      try {
        const res = await apiFetch('/api/vestir-addon/confirm-garments', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ job_id: jobId, selected_part_ids: selectedPartIds }),
        });
        const data = await parseAddonResponse<ConfirmResult>(res, 'Confirm failed');
        return data;
      } catch (err) {
        const message = err instanceof Error ? err.message : 'Confirm failed';
        setError(message);
        throw err;
      } finally {
        setLoading(false);
      }
    },
    [],
  );

  const reparsePart = useCallback(
    async (jobId: string, partId: string): Promise<ReparsePartResult> => {
      setLoading(true);
      setError(null);
      try {
        const res = await apiFetch('/api/vestir-addon/reparse-part', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ job_id: jobId, part_id: partId }),
        });
        const data = await parseAddonResponse<ReparsePartResult>(res, 'Re-analyze failed');
        return data;
      } catch (err) {
        const message = err instanceof Error ? err.message : 'Re-analyze failed';
        setError(message);
        throw err;
      } finally {
        setLoading(false);
      }
    },
    [],
  );

  const startLiveScan = useCallback(async (): Promise<LiveScanStartResult> => {
    setError(null);
    const form = new FormData();
    if (wardrobeId) form.append('wardrobe_id', wardrobeId);
    const visionOnly =
      import.meta.env.VITE_LIVE_SCAN_VISION_ONLY === 'true'
      || import.meta.env.VITE_LIVE_SCAN_VISION_ONLY === '1';
    form.append('vision_only', visionOnly ? 'true' : 'false');
    const res = await apiFetch('/api/vestir-addon/live-scan/start', { method: 'POST', body: form });
    return parseAddonResponse<LiveScanStartResult>(res, 'Could not start live scan');
  }, [wardrobeId]);

  const sendLiveFrame = useCallback(
    async (jobId: string, frameBlob: Blob): Promise<LiveScanFrameResult> => {
      const form = new FormData();
      form.append('file', frameBlob, 'frame.jpg');
      const res = await apiFetch(`/api/vestir-addon/live-scan/${jobId}/frame`, { method: 'POST', body: form });
      return parseAddonResponse<LiveScanFrameResult>(res, 'Frame processing failed');
    },
    [],
  );

  /** User tapped a bbox — returns GrabCut thumbnail + Gemini details. */
  const selectGarment = useCallback(
    async (jobId: string, trackId: number, box: number[]): Promise<LiveScanSelectResult> => {
      const res = await apiFetch(`/api/vestir-addon/live-scan/${jobId}/select`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ track_id: trackId, box }),
      });
      return parseAddonResponse<LiveScanSelectResult>(res, 'Could not process garment');
    },
    [],
  );

  /** User confirmed details — saves directly to wardrobe, returns garment_id. */
  const saveGarment = useCallback(
    async (jobId: string, trackId: number, details: GarmentDetails): Promise<LiveScanSaveResult> => {
      const res = await apiFetch(`/api/vestir-addon/live-scan/${jobId}/save`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ track_id: trackId, details }),
      });
      return parseAddonResponse<LiveScanSaveResult>(res, 'Could not save garment');
    },
    [],
  );

  const fetchLiveScanTray = useCallback(async (jobId: string): Promise<LiveScanTrayResult> => {
    const res = await apiFetch(`/api/vestir-addon/live-scan/${jobId}/tray`);
    return parseAddonResponse<LiveScanTrayResult>(res, 'Could not load scan tray');
  }, []);

  const closeLiveScan = useCallback(async (jobId: string): Promise<void> => {
    await apiFetch(`/api/vestir-addon/live-scan/${jobId}/close`, { method: 'POST' });
  }, []);

  return {
    upload,
    selectPerson,
    confirmGarments,
    reparsePart,
    pollJob,
    startLiveScan,
    sendLiveFrame,
    selectGarment,
    saveGarment,
    fetchLiveScanTray,
    closeLiveScan,
    loading,
    error,
    setError,
  };
}

export function labelDisplay(label: string) {
  if (!label) return '';
  if (label.includes('·')) return label;
  return label.replace(/_/g, ' ');
}

export function defaultSelectedIds(garments: GarmentCard[]) {
  return garments.filter((g) => g.selected).map((g) => g.part_id);
}
