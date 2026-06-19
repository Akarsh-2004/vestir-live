import { useEffect, useState } from 'react';
import { ArrowLeft, Pencil, Trash2, Wand2 } from 'lucide-react';
import { motion } from 'framer-motion';
import type { WardrobeItem } from './types';
import { apiFetch, getBackendUrl } from '../../lib/api';
import {
  itemDisplayImagePath,
  itemDisplayType,
  itemTitle,
  primaryColorLabel,
  resolveAssetUrl,
  secondaryColorLabel,
  userFacingTags,
} from './utils';
import { prefetchFinishFit } from '../finish-my-fit/finishFitCache';
import './wardrobe-views.css';
import './vestir-home.css';

const FMF_BRIDGE_URL = 'http://127.0.0.1:8012';
const FMF_APP_URL = 'http://localhost:5189';

const EDIT_CATEGORIES = [
  { label: 'Top', garment_type: 'top', composer_category: 'top' as const },
  { label: 'Bottom', garment_type: 'bottom', composer_category: 'bottom' as const },
  { label: 'Shoes', garment_type: 'shoes', composer_category: 'shoes' as const },
  { label: 'Hat', garment_type: 'hat', composer_category: 'hat' as const },
  { label: 'Outerwear', garment_type: 'outerwear', composer_category: 'top' as const },
];

interface ItemDraft {
  garment_type: string;
  composer_category: string;
  subtype: string;
  brand: string;
  material: string;
  pattern: string;
  fit: string;
  style: string;
  occasion: string;
  season: string;
}

interface ItemDetailViewProps {
  itemId: string;
  fallbackItem?: WardrobeItem;
  wardrobeName?: string;
  onBack: () => void;
  onDelete: (itemId: string) => void;
  onItemUpdated?: (item: WardrobeItem) => void;
  /** When provided, navigates in-app (Phase 2 unified). When absent, opens external FMF app. */
  onFinishMyFit?: (itemId: string) => void;
}

function draftFromItem(item: WardrobeItem): ItemDraft {
  const gt = (item.garment_type || 'top').toLowerCase();
  const cat = EDIT_CATEGORIES.find((c) => c.garment_type === gt) ?? EDIT_CATEGORIES[0];
  return {
    garment_type: cat.garment_type,
    composer_category: item.composer_category || cat.composer_category,
    subtype: item.subtype || '',
    brand: item.brand && item.brand !== 'Unknown' ? item.brand : '',
    material: item.material || item.advanced_tags?.material || '',
    pattern: item.pattern || item.advanced_tags?.pattern || '',
    fit: item.fit || '',
    style: item.style || '',
    occasion: item.occasion || item.advanced_tags?.occasion_tags?.join(', ') || '',
    season: item.season || item.advanced_tags?.seasonality || '',
  };
}

export function ItemDetailView({
  itemId,
  fallbackItem,
  wardrobeName = 'Main closet',
  onBack,
  onDelete,
  onItemUpdated,
  onFinishMyFit,
}: ItemDetailViewProps) {
  const [item, setItem] = useState<WardrobeItem | null>(fallbackItem ?? null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [isBridging, setIsBridging] = useState(false);
  const [bridgeError, setBridgeError] = useState<string | null>(null);
  const [isEditing, setIsEditing] = useState(false);
  const [isSaving, setIsSaving] = useState(false);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [draft, setDraft] = useState<ItemDraft | null>(null);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      setLoading(true);
      setError(null);
      try {
        const res = await apiFetch(`/api/wardrobe/${itemId}`);
        if (!res.ok) throw new Error('Item not found');
        const data = await res.json();
        if (!cancelled) setItem(data.item);
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to load item');
          if (fallbackItem) setItem(fallbackItem);
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [itemId, fallbackItem]);

  useEffect(() => {
    prefetchFinishFit(itemId);
  }, [itemId]);

  const beginEditing = () => {
    if (!item) return;
    setDraft(draftFromItem(item));
    setSaveError(null);
    setIsEditing(true);
  };

  const cancelEditing = () => {
    setIsEditing(false);
    setDraft(null);
    setSaveError(null);
  };

  const handleSave = async () => {
    if (!item || !draft) return;
    setIsSaving(true);
    setSaveError(null);
    try {
      const res = await apiFetch(`/api/wardrobe/${item.id}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          garment_type: draft.garment_type,
          composer_category: draft.composer_category,
          subtype: draft.subtype || null,
          brand: draft.brand || null,
          material: draft.material || null,
          pattern: draft.pattern || null,
          fit: draft.fit || null,
          style: draft.style || null,
          occasion: draft.occasion || null,
          season: draft.season || null,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(typeof err.detail === 'string' ? err.detail : 'Could not save changes');
      }
      const data = await res.json();
      const updated = data.item as WardrobeItem;
      setItem(updated);
      onItemUpdated?.(updated);
      setIsEditing(false);
      setDraft(null);
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : 'Save failed');
    } finally {
      setIsSaving(false);
    }
  };

  const handleFinishMyFit = async () => {
    if (!item) return;

    // Phase 2 (unified): navigate in-app
    if (onFinishMyFit) {
      onFinishMyFit(item.id);
      return;
    }

    // Phase 1 (side-by-side): bridge to external FMF app on :8012/:5189
    setIsBridging(true);
    setBridgeError(null);
    try {
      const vestirBase = getBackendUrl();
      const imagePath = item.image_path.startsWith('/') ? item.image_path : `/${item.image_path}`;
      const vestirImageUrl = `${vestirBase}${imagePath}`;

      const payload = {
        vestir_image_url: vestirImageUrl,
        garment_type: item.garment_type,
        composer_category: item.composer_category ?? undefined,
        subtype: item.subtype ?? undefined,
        brand: item.brand ?? undefined,
        material: item.material ?? undefined,
        style: item.style ?? undefined,
        pattern: item.pattern ?? undefined,
        fit: item.fit ?? undefined,
        occasion: item.occasion ?? undefined,
        season: item.season ?? undefined,
        colors: item.colors ?? [],
        tags: item.tags ?? [],
      };

      const res = await fetch(`${FMF_BRIDGE_URL}/api/bridge/import-item`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(typeof err.detail === 'string' ? err.detail : 'Bridge import failed');
      }

      const data = await res.json() as { fmf_item_id: string; category?: string };
      const params = new URLSearchParams({ focus_item: data.fmf_item_id });
      if (data.category) params.set('focus_category', data.category);
      window.open(`${FMF_APP_URL}?${params.toString()}`, '_blank', 'noopener,noreferrer');
    } catch (err) {
      setBridgeError(err instanceof Error ? err.message : 'Could not open Finish My Fit');
    } finally {
      setIsBridging(false);
    }
  };

  if (loading && !item) {
    return (
      <section className="detail-screen">
        <p className="caption">Loading…</p>
      </section>
    );
  }

  if (!item) {
    return (
      <section className="detail-screen empty-state">
        <h3>{error || 'Item not found'}</h3>
        <button type="button" className="secondary-button" onClick={onBack}>
          <ArrowLeft size={16} /> Back
        </button>
      </section>
    );
  }

  const advanced = item.advanced_tags;
  const secondaryColor = secondaryColorLabel(item);
  const visibleTags = userFacingTags(item.tags, item);

  return (
    <motion.section
      className="detail-screen"
      initial={{ opacity: 0, x: 16 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ duration: 0.25 }}
    >
      <header className="detail-top">
        <button type="button" className="icon-button" onClick={onBack} aria-label="Back">
          <ArrowLeft size={18} />
        </button>
        {isEditing ? (
          <div className="detail-edit-actions">
            <button type="button" className="detail-text-btn" onClick={cancelEditing} disabled={isSaving}>
              Cancel
            </button>
            <button type="button" className="detail-text-btn detail-text-btn--primary" onClick={handleSave} disabled={isSaving}>
              {isSaving ? 'Saving…' : 'Save'}
            </button>
          </div>
        ) : (
          <button type="button" className="icon-button" aria-label="Edit item details" onClick={beginEditing}>
            <Pencil size={16} />
          </button>
        )}
      </header>

      <div className="detail-photo-wrap">
        <img src={resolveAssetUrl(itemDisplayImagePath(item))} alt={itemTitle(item)} className="detail-photo" />
      </div>

      <div className="detail-fmf-cta">
        <button
          type="button"
          className="fmf-cta-button"
          onClick={handleFinishMyFit}
          disabled={isBridging}
          aria-label="Open in Finish My Fit outfit composer"
        >
          <Wand2 size={16} />
          {isBridging ? 'Opening…' : 'Finish My Fit'}
        </button>
        {bridgeError && (
          <p className="fmf-cta-error caption">{bridgeError}</p>
        )}
      </div>

      {saveError && <p className="detail-save-error caption">{saveError}</p>}

      <div className="detail-fields">
        {isEditing && draft ? (
          <>
            <DetailInput
              label="Type"
              value={draft.subtype}
              onChange={(v) => setDraft({ ...draft, subtype: v })}
              placeholder="e.g. Black trousers"
            />
            <div className="detail-field">
              <span className="label-text">Category</span>
              <div className="detail-category-row">
                {EDIT_CATEGORIES.map((cat) => (
                  <button
                    key={cat.garment_type}
                    type="button"
                    className={`detail-category-chip ${draft.garment_type === cat.garment_type ? 'detail-category-chip--active' : ''}`}
                    onClick={() =>
                      setDraft({
                        ...draft,
                        garment_type: cat.garment_type,
                        composer_category: cat.composer_category,
                      })
                    }
                  >
                    {cat.label}
                  </button>
                ))}
              </div>
            </div>
            <DetailInput label="Brand" value={draft.brand} onChange={(v) => setDraft({ ...draft, brand: v })} />
            <DetailInput label="Material" value={draft.material} onChange={(v) => setDraft({ ...draft, material: v })} />
            <DetailInput label="Pattern" value={draft.pattern} onChange={(v) => setDraft({ ...draft, pattern: v })} />
            <DetailInput label="Fit" value={draft.fit} onChange={(v) => setDraft({ ...draft, fit: v })} />
            <DetailInput label="Style" value={draft.style} onChange={(v) => setDraft({ ...draft, style: v })} />
            <DetailInput label="Occasion" value={draft.occasion} onChange={(v) => setDraft({ ...draft, occasion: v })} />
            <DetailInput label="Season" value={draft.season} onChange={(v) => setDraft({ ...draft, season: v })} />
          </>
        ) : (
          <>
            <DetailField label="Type" value={itemDisplayType(item)} />
            <DetailField label="Category" value={item.garment_type} />
            <DetailField label="Primary colour" value={primaryColorLabel(item)} />
            <DetailField label="Secondary colour" value={secondaryColor} />
            <DetailField label="Brand" value={item.brand && item.brand !== 'Unknown' ? item.brand : undefined} />
            <DetailField label="Material" value={item.material || advanced?.material} />
            <DetailField label="Pattern" value={item.pattern || advanced?.pattern} />
            <DetailField label="Fit" value={item.fit} />
            <DetailField label="Style" value={item.style} />
            <DetailField label="Occasion" value={item.occasion || advanced?.occasion_tags?.join(', ')} />
            <DetailField label="Season" value={item.season || advanced?.seasonality} />
          </>
        )}
      </div>

      {visibleTags.length > 0 && (
        <section className="detail-tags-block">
          <h3 className="label-text">Tags</h3>
          <div className="tag-row">
            {visibleTags.map((tag, index) => (
              <span key={`${tag}-${index}`} className="tag-chip">
                {tag}
              </span>
            ))}
          </div>
        </section>
      )}

      {(item.colors || []).length > 0 && (
        <section className="detail-tags-block">
          <h3 className="label-text">Colour palette</h3>
          <div className="swatches swatches-lg">
            {item.colors.map((color, index) => (
              <div key={index} className="swatch-chip">
                <i style={{ backgroundColor: `rgb(${color.rgb.join(',')})` }} />
                <span>{Math.round((color.weight || 0) * 100)}%</span>
              </div>
            ))}
          </div>
        </section>
      )}

      <p className="detail-wardrobe-note caption">{wardrobeName}</p>

      <button
        type="button"
        className="danger-link detail-delete"
        onClick={() => {
          onDelete(item.id);
          onBack();
        }}
      >
        <Trash2 size={14} /> Delete item
      </button>
    </motion.section>
  );
}

function DetailField({ label, value }: { label: string; value?: string | null }) {
  if (!value) return null;
  return (
    <div className="detail-field">
      <span className="label-text">{label}</span>
      <span className="body-text">{value}</span>
    </div>
  );
}

function DetailInput({
  label,
  value,
  onChange,
  placeholder,
}: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
}) {
  return (
    <label className="detail-field detail-field--edit">
      <span className="label-text">{label}</span>
      <input
        className="detail-input"
        type="text"
        value={value}
        placeholder={placeholder}
        onChange={(e) => onChange(e.target.value)}
      />
    </label>
  );
}
