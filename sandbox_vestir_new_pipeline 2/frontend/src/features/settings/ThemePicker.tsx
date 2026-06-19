import { Palette } from 'lucide-react';
import { THEMES, type ThemeId } from './constants';

interface ThemePickerProps {
  active: ThemeId;
  onChange: (theme: ThemeId) => void;
}

export function ThemePicker({ active, onChange }: ThemePickerProps) {
  return (
    <div className="settings-card">
      <h3 className="settings-card-title">
        <Palette size={16} /> Appearance
      </h3>
      <p className="settings-card-hint">Choose a colour theme for the app.</p>
      <div className="settings-theme-row" role="list" aria-label="Theme options">
        {THEMES.map((t) => (
          <button
            key={t.value}
            type="button"
            role="listitem"
            className={`settings-theme-swatch ${active === t.value ? 'active' : ''}`}
            style={{ background: t.color }}
            title={t.label}
            aria-label={t.label}
            aria-pressed={active === t.value}
            onClick={() => onChange(t.value)}
          />
        ))}
      </div>
      <p className="settings-theme-label">
        {THEMES.find((t) => t.value === active)?.label ?? 'Warm'}
      </p>
    </div>
  );
}
