export const THEMES = [
  { value: 'warm', label: 'Warm', color: '#c8a18a' },
  { value: 'cool', label: 'Cool', color: '#6b8cae' },
  { value: 'dark', label: 'Dark', color: '#2a2d35' },
  { value: 'vibrant', label: 'Vibrant', color: '#8c5c8c' },
  { value: 'nature', label: 'Nature', color: '#7a9c6a' },
  { value: 'ocean', label: 'Ocean', color: '#5a8a9c' },
] as const;

export type ThemeId = (typeof THEMES)[number]['value'];

export interface SizeMeasurement {
  label: string;
  value: string;
  unit: string;
}

export interface UserProfile {
  name: string;
  height: string;
  weight: string;
  photoUrl: string;
  preferences: {
    theme: ThemeId;
    geminiApiKey: string;
    backendUrl: string;
  };
}

export const DEFAULT_MEASUREMENTS: SizeMeasurement[] = [
  { label: 'Chest', value: '', unit: 'cm' },
  { label: 'Waist', value: '', unit: 'cm' },
  { label: 'Hips', value: '', unit: 'cm' },
  { label: 'Inseam', value: '', unit: 'cm' },
  { label: 'Shoulder', value: '', unit: 'cm' },
  { label: 'Sleeve', value: '', unit: 'cm' },
  { label: 'Neck', value: '', unit: 'cm' },
  { label: 'Height', value: '', unit: 'cm' },
];

export const DEFAULT_PROFILE: UserProfile = {
  name: 'User',
  height: '',
  weight: '',
  photoUrl: '',
  preferences: {
    theme: 'warm',
    geminiApiKey: '',
    backendUrl: 'http://127.0.0.1:8011',
  },
};

export const MEASUREMENT_PLACEHOLDERS: Record<string, string> = {
  Chest: '96',
  Waist: '81',
  Hips: '99',
  Inseam: '78',
  Shoulder: '44',
  Sleeve: '62',
  Neck: '38',
  Height: '175',
};
