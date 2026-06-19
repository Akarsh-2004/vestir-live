import { Ruler } from 'lucide-react';
import { MEASUREMENT_PLACEHOLDERS } from './constants';
import type { SizeMeasurement } from './constants';

interface SizeMeasurementsPanelProps {
  measurements: SizeMeasurement[];
  filledCount: number;
  onUpdate: (label: string, value: string) => void;
}

export function SizeMeasurementsPanel({
  measurements,
  filledCount,
  onUpdate,
}: SizeMeasurementsPanelProps) {
  const total = measurements.length;

  return (
    <div className="settings-size-panel">
      <div className="settings-size-header">
        <h3 className="settings-card-title">
          <Ruler size={16} /> Size chart
        </h3>
        <span className="settings-size-pill">
          {filledCount}/{total} filled
        </span>
      </div>

      <div className="size-visual settings-size-visual">
        <div className="size-body">
          <div className="body-silhouette">
            <Ruler size={36} strokeWidth={1.25} />
            <span>Body measurements power fit recommendations and try-on alignment.</span>
          </div>
        </div>
      </div>

      <div className="size-grid">
        {measurements.map((m) => (
          <div className="size-field" key={m.label}>
            <label>
              {m.label} ({m.unit})
            </label>
            <div className="size-input-row">
              <input
                type="number"
                inputMode="decimal"
                value={m.value}
                placeholder={MEASUREMENT_PLACEHOLDERS[m.label] || '--'}
                onChange={(e) => onUpdate(m.label, e.target.value)}
                aria-label={`${m.label} in ${m.unit}`}
              />
              <span className="size-unit">{m.unit}</span>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
