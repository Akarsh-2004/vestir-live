export type ComposerCategory = 'hat' | 'top' | 'bottom' | 'shoes';

export interface ColorProfile {
  rgb: number[];
  weight: number;
  oklch?: number[];
}

export interface AdvancedTags {
  aesthetic_tags?: string[];
  occasion_tags?: string[];
  seasonality?: string;
  formality?: string;
  silhouette?: string;
  pairing_suggestions?: string[];
  vibe_tags?: string[];
  confidence_score?: number;
  gemini_model?: string;
  subtype?: string;
  material?: string;
  construction?: string;
  pattern?: string;
}

export interface WardrobeItem {
  id: string;
  garment_type: string;
  fit?: string;
  material?: string;
  construction?: string;
  pattern?: string;
  subtype?: string;
  brand?: string;
  style?: string;
  occasion?: string;
  season?: string;
  archetype?: string;
  layering_role?: string;
  pairing_suggestions?: string[];
  colors: ColorProfile[];
  tags: string[];
  advanced_tags?: AdvancedTags;
  image_path: string;
  aligned_image_path?: string;
  composer_category?: ComposerCategory;
  scene_type?: string;
  source_job_id?: string;
}

export interface FinishFitSuggestion {
  item: WardrobeItem;
  score: number;
  color_harmony?: number;
  style_match?: boolean;
}

export interface FinishFitResult {
  locked_item: WardrobeItem;
  style_name: string;
  explanation: string;
  suggestions: Record<string, FinishFitSuggestion[]>;
}
