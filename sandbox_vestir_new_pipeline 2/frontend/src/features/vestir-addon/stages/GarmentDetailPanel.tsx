import { useState } from 'react';
import { X, Plus, Minus } from 'lucide-react';
import type { GarmentDetails, LiveScanSelectResult } from '../types';

interface GarmentDetailPanelProps {
  data: LiveScanSelectResult;
  saving: boolean;
  onSave: (details: GarmentDetails) => void;
  onDismiss: () => void;
}

function sourceLabel(source?: string) {
  if (source === 'gemini') return 'AI identified';
  if (source === 'offline') return 'Offline estimate';
  return 'Vision estimate';
}

const CATEGORIES = ['top', 'bottom', 'dress', 'outerwear', 'footwear', 'accessory'];
const PATTERNS = ['solid', 'striped', 'plaid', 'floral', 'graphic', 'abstract', 'textured'];

export function GarmentDetailPanel({ data, saving, onSave, onDismiss }: GarmentDetailPanelProps) {
  const [category, setCategory] = useState(data.category || 'top');
  const [color, setColor] = useState(data.color || '');
  const [pattern, setPattern] = useState(data.pattern || 'solid');
  const [brandGuess, setBrandGuess] = useState(data.brand_guess || '');
  const [tags, setTags] = useState<string[]>(data.occasion_tags || []);
  const [tagInput, setTagInput] = useState('');

  const addTag = (raw: string) => {
    const t = raw.trim().toLowerCase();
    if (t && !tags.includes(t)) setTags((prev) => [...prev, t]);
    setTagInput('');
  };

  const removeTag = (t: string) => setTags((prev) => prev.filter((x) => x !== t));

  const handleSave = () => {
    onSave({ category, color, pattern, brand_guess: brandGuess || undefined, occasion_tags: tags });
  };

  return (
    <>
      {/* Backdrop */}
      <div className="garment-panel-backdrop" onClick={onDismiss} />

      {/* Slide-up panel */}
      <div className="garment-detail-panel">
        {/* Drag handle */}
        <div className="panel-drag-handle" />

        {/* Header row */}
        <div className="panel-header">
          <span className="panel-title">Scanned garment</span>
          <span className="panel-source-badge">{sourceLabel(data.metadata_source)}</span>
          <button className="panel-close-btn" onClick={onDismiss} aria-label="Dismiss">
            <X size={18} />
          </button>
        </div>

        <div className="panel-body">
          {/* Thumbnail */}
          <div className="panel-thumbnail-wrap">
            <img
              src={data.thumbnail_b64}
              alt="Garment crop"
              className="panel-thumbnail"
            />
          </div>

          {data.description && (
            <p className="panel-ai-description">{data.description}</p>
          )}

          {/* Fields */}
          <div className="panel-fields">
            {/* Category */}
            <label className="panel-field-label">Type</label>
            <div className="chip-row">
              {CATEGORIES.map((c) => (
                <button
                  key={c}
                  className={`detail-chip${category === c ? ' active' : ''}`}
                  onClick={() => setCategory(c)}
                >
                  {c}
                </button>
              ))}
            </div>

            {/* Color */}
            <label className="panel-field-label">Colour</label>
            <input
              className="panel-input"
              value={color}
              onChange={(e) => setColor(e.target.value)}
              placeholder="e.g. navy blue"
              maxLength={40}
            />

            {/* Pattern */}
            <label className="panel-field-label">Pattern</label>
            <div className="chip-row">
              {PATTERNS.map((p) => (
                <button
                  key={p}
                  className={`detail-chip${pattern === p ? ' active' : ''}`}
                  onClick={() => setPattern(p)}
                >
                  {p}
                </button>
              ))}
            </div>

            {data.material && (
              <>
                <label className="panel-field-label">Material</label>
                <p className="panel-readonly-value">{data.material}</p>
              </>
            )}

            {data.style && (
              <>
                <label className="panel-field-label">Style</label>
                <p className="panel-readonly-value">{data.style}</p>
              </>
            )}

            {/* Brand */}
            <label className="panel-field-label">Brand (optional)</label>
            <input
              className="panel-input"
              value={brandGuess}
              onChange={(e) => setBrandGuess(e.target.value)}
              placeholder="e.g. Zara, H&M"
              maxLength={40}
            />

            {/* Occasion tags */}
            <label className="panel-field-label">Occasions</label>
            <div className="tag-row">
              {tags.map((t) => (
                <span key={t} className="occasion-tag">
                  {t}
                  <button
                    className="tag-remove-btn"
                    onClick={() => removeTag(t)}
                    aria-label={`Remove ${t}`}
                  >
                    <Minus size={10} />
                  </button>
                </span>
              ))}
              <div className="tag-add-row">
                <input
                  className="panel-input tag-input"
                  value={tagInput}
                  onChange={(e) => setTagInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ',') {
                      e.preventDefault();
                      addTag(tagInput);
                    }
                  }}
                  placeholder="casual, office…"
                  maxLength={30}
                />
                <button
                  className="tag-add-btn"
                  onClick={() => addTag(tagInput)}
                  disabled={!tagInput.trim()}
                  aria-label="Add tag"
                >
                  <Plus size={14} />
                </button>
              </div>
            </div>
          </div>
        </div>

        {/* Action buttons */}
        <div className="panel-actions">
          <button className="btn-ghost panel-dismiss-btn" onClick={onDismiss}>
            Dismiss
          </button>
          <button
            className="btn-primary panel-save-btn"
            onClick={handleSave}
            disabled={saving || !color.trim()}
          >
            {saving ? 'Saving…' : 'Add to Wardrobe'}
          </button>
        </div>
      </div>
    </>
  );
}
