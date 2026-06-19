export type AddonJobStatus =
  | 'queued'
  | 'requires_selection'
  | 'parsing'
  | 'requires_garment_review'
  | 'enriching'
  | 'completed'
  | 'failed';

export type AddonStep = 'upload' | 'live-scan' | 'person' | 'processing' | 'review' | 'complete';

export interface PersonPolygon {
  id: number;
  confidence: number;
  box: number[];
  polygon: number[][];
}

export interface GarmentCard {
  part_id: string;
  label: string;
  garment_type: string;
  display_name?: string;
  category: string;
  preview_url: string;
  internal_confidence: number;
  confidence_label?: string;
  classification_reasons?: string[];
  selected: boolean;
  pixel_area?: number;
}

export interface UploadResult {
  job_id: string;
  status: AddonJobStatus;
  people?: PersonPolygon[];
  image_url?: string;
  width?: number;
  height?: number;
  garments?: GarmentCard[];
  cutout_url?: string;
}

export interface ConfirmResult {
  job_id: string;
  status: AddonJobStatus;
  ingested_item_ids: string[];
}

export interface ReparsePartResult {
  job_id: string;
  status: AddonJobStatus;
  garment: GarmentCard;
}

// ─── Live scan: tap-to-save ───────────────────────────────────────────────

export interface LiveScanStartResult {
  job_id: string;
  status: AddonJobStatus;
  vision_only?: boolean;
  capture_mode?: string;
  detect_interval?: number;
  ready_score?: number;
  stable_frames_required?: number;
  tray_poll_ms?: number;
  dev_overlay?: boolean;
}

/** One bbox returned per frame — quality_score drives visual styling only. */
export interface LiveScanDetection {
  track_id: number;
  box: number[];
  class_name: string;
  confidence: number;
  quality_score: number;
  garment_confidence?: number;
  quality_reasons?: string[];
  guidance_hint?: string;
  ready_to_capture?: boolean;
  track_status?: string;
  polygon?: number[][];
}

export interface LiveScanFrameResult {
  job_id: string;
  frame_idx: number;
  detections: LiveScanDetection[];
  detection_mode?: string;
  people_in_frame?: boolean;
  scene_mode?: string;
  motion_still?: boolean;
  capture_mode?: string;
}

/** Returned by POST /select — shown in the slide-up detail panel. */
export interface LiveScanSelectResult {
  track_id: number;
  thumbnail_b64: string;   // data:image/png;base64,...
  category: string;
  color: string;
  pattern: string;
  brand_guess?: string;
  material?: string;
  style?: string;
  description?: string;
  metadata_source?: string;
  occasion_tags: string[];
}

export interface LiveScanScannedItem {
  capture_id?: string;
  track_id: number;
  thumbnail_b64: string;
  label: string;
  status: 'processing' | 'saved' | 'review' | 'rejected' | 'identified';
  stage?: string;
}

export interface LiveScanTrayResult {
  job_id: string;
  items: Array<{
    capture_id: string;
    track_id: number;
    status: string;
    stage: string;
    label: string;
    thumbnail_b64?: string | null;
    garment_id?: string | null;
    category?: string | null;
    color?: string | null;
  }>;
}

export interface LiveScanSaveResult {
  garment_id: string;
  success: boolean;
}

export interface GarmentDetails {
  category: string;
  color: string;
  pattern: string;
  brand_guess?: string;
  occasion_tags: string[];
}
