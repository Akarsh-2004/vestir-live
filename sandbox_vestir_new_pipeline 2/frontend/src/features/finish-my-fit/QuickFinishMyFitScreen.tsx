import { useEffect, useMemo, useState } from 'react';
import { ArrowLeft, UserRound, Wand2 } from 'lucide-react';
import { motion } from 'framer-motion';
import { apiFetch, resolveAssetUrl } from '../../lib/api';
import { dataUrlToFile } from '../../lib/profilePhoto';
import { getStoredProfile } from '../../hooks/useUserSettings';
import { useAuth } from '../../hooks/useAuth';
import type { WardrobeItem } from '../wardrobe/types';
import { itemTitle } from '../wardrobe/utils';
import './quick-finish-my-fit.css';

interface SuggestionEntry {
  item: WardrobeItem;
  score: number;
}

interface FinishFitResponse {
  locked_item: WardrobeItem;
  style_name: string;
  explanation: string;
  suggestions: Record<string, SuggestionEntry[]>;
}

interface QuickFinishMyFitScreenProps {
  closetItems: WardrobeItem[];
  wardrobeId?: string;
  initialLockedItemId?: string | null;
  onBack: () => void;
  onOpenAdvanced: (lockedItemId: string) => void;
}

function searchableText(item: WardrobeItem): string {
  return [
    itemTitle(item),
    item.garment_type,
    item.subtype,
    item.style,
    item.material,
    ...(item.tags || []),
  ]
    .filter(Boolean)
    .join(' ')
    .toLowerCase();
}

function tryOnResultUrl(imageUrl: string | undefined): string {
  if (!imageUrl) return '';
  return resolveAssetUrl(`data/storage/${imageUrl}`);
}

export function QuickFinishMyFitScreen({
  closetItems,
  wardrobeId = 'main',
  initialLockedItemId,
  onBack,
  onOpenAdvanced,
}: QuickFinishMyFitScreenProps) {
  const { user } = useAuth();
  const [query, setQuery] = useState('');
  const [lockedItemId, setLockedItemId] = useState<string | null>(initialLockedItemId || null);
  const [fitData, setFitData] = useState<FinishFitResponse | null>(null);
  const [loadingSuggestions, setLoadingSuggestions] = useState(false);
  const [suggestionError, setSuggestionError] = useState<string | null>(null);
  const [userPhotoFile, setUserPhotoFile] = useState<File | null>(null);
  const [userPhotoPreview, setUserPhotoPreview] = useState<string>('');
  const [tryOnLoadingId, setTryOnLoadingId] = useState<string | null>(null);
  const [tryOnError, setTryOnError] = useState<string | null>(null);
  const [tryOnImageUrl, setTryOnImageUrl] = useState<string>('');
  const [tryOnGarmentTitle, setTryOnGarmentTitle] = useState<string>('');

  const filteredItems = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return closetItems;
    return closetItems.filter((item) => searchableText(item).includes(q));
  }, [closetItems, query]);

  const lockedItem = useMemo(
    () => closetItems.find((item) => item.id === lockedItemId) || null,
    [closetItems, lockedItemId],
  );

  const flattenedSuggestions = useMemo(() => {
    if (!fitData) return [] as Array<SuggestionEntry & { category: string }>;
    const rows: Array<SuggestionEntry & { category: string }> = [];
    Object.entries(fitData.suggestions || {}).forEach(([category, list]) => {
      list.forEach((entry) => rows.push({ ...entry, category }));
    });
    return rows;
  }, [fitData]);

  useEffect(() => {
    if (lockedItemId || closetItems.length === 0) return;
    setLockedItemId(initialLockedItemId || closetItems[0].id);
  }, [lockedItemId, closetItems, initialLockedItemId]);

  useEffect(() => {
    let cancelled = false;
    const profile = getStoredProfile(user?.id);
    if (!profile.photoUrl || userPhotoFile) return;

    void (async () => {
      let file: File | null = null;
      if (profile.photoUrl.startsWith('data:')) {
        file = await dataUrlToFile(profile.photoUrl, 'profile.jpg');
      } else if (profile.photoUrl.startsWith('http')) {
        try {
          const res = await fetch(profile.photoUrl);
          const blob = await res.blob();
          file = new File([blob], 'profile.jpg', { type: blob.type || 'image/jpeg' });
        } catch {
          file = null;
        }
      }
      if (!file || cancelled) return;
      setUserPhotoFile(file);
      setUserPhotoPreview(profile.photoUrl);
    })();

    return () => {
      cancelled = true;
    };
  }, [user?.id, userPhotoFile]);

  useEffect(() => {
    let cancelled = false;
    if (!lockedItemId) {
      setFitData(null);
      return;
    }

    (async () => {
      setLoadingSuggestions(true);
      setSuggestionError(null);
      try {
        const res = await apiFetch(
          `/api/matching/finish-fit/${lockedItemId}?wardrobe_id=${encodeURIComponent(wardrobeId)}`,
        );
        if (!res.ok) {
          throw new Error('Could not load suggestions');
        }
        const data: FinishFitResponse = await res.json();
        if (!cancelled) setFitData(data);
      } catch (err) {
        if (!cancelled) {
          setFitData(null);
          setSuggestionError(err instanceof Error ? err.message : 'Failed to load suggestions');
        }
      } finally {
        if (!cancelled) setLoadingSuggestions(false);
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [lockedItemId]);

  const handlePhotoChange = (file: File | null) => {
    if (!file) return;
    setUserPhotoFile(file);
    setUserPhotoPreview((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return URL.createObjectURL(file);
    });
    setTryOnError(null);
  };

  useEffect(() => {
    return () => {
      if (userPhotoPreview) URL.revokeObjectURL(userPhotoPreview);
    };
  }, [userPhotoPreview]);

  const runTryOn = async (garment: WardrobeItem) => {
    if (!userPhotoFile) {
      setTryOnError('Upload your selfie first to generate your try-on.');
      return;
    }
    setTryOnError(null);
    setTryOnLoadingId(garment.id);
    try {
      const formData = new FormData();
      formData.append('user_photo', userPhotoFile, userPhotoFile.name || 'user.jpg');
      formData.append('garment_id', garment.id);

      const res = await apiFetch('/api/tryon/composite', {
        method: 'POST',
        body: formData,
      });
      const payload = await res.json().catch(() => ({}));
      if (!res.ok) {
        const detail = payload?.detail;
        throw new Error(typeof detail === 'string' ? detail : 'Try-on generation failed');
      }

      setTryOnImageUrl(tryOnResultUrl(payload.image_url));
      setTryOnGarmentTitle(itemTitle(garment));
    } catch (err) {
      setTryOnError(err instanceof Error ? err.message : 'Try-on generation failed');
    } finally {
      setTryOnLoadingId(null);
    }
  };

  return (
    <section className="qfmf-screen">
      <header className="qfmf-header">
        <button type="button" className="icon-button" onClick={onBack} aria-label="Back">
          <ArrowLeft size={18} />
        </button>
        <div className="qfmf-title-wrap">
          <span className="qfmf-title">Quick Finish My Fit</span>
          <span className="qfmf-subtitle">See yourself wearing the look before buying</span>
        </div>
      </header>

      <div className="qfmf-section">
        <label className="qfmf-label" htmlFor="qfmf-selfie-input">
          <UserRound size={14} />
          Your selfie
        </label>
        <div className="qfmf-selfie-row">
          <label className="qfmf-upload-btn" htmlFor="qfmf-selfie-input">
            {userPhotoFile ? 'Change selfie' : 'Upload selfie'}
          </label>
          <input
            id="qfmf-selfie-input"
            type="file"
            accept="image/*"
            className="qfmf-file-input"
            onChange={(e) => handlePhotoChange(e.target.files?.[0] || null)}
          />
          {userPhotoPreview && <img src={userPhotoPreview} alt="Your selfie" className="qfmf-selfie-preview" />}
        </div>
      </div>

      <div className="qfmf-section">
        <div className="qfmf-lock-header">
          <h3>Lock your starter piece</h3>
          {lockedItem && (
            <button type="button" className="qfmf-advanced-btn" onClick={() => onOpenAdvanced(lockedItem.id)}>
              <Wand2 size={14} />
              Open Advanced
            </button>
          )}
        </div>
        <input
          className="qfmf-search"
          placeholder="Search wardrobe..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <div className="qfmf-items-scroll">
          {filteredItems.map((item) => {
            const active = item.id === lockedItemId;
            return (
              <button
                key={item.id}
                type="button"
                className={`qfmf-item-card ${active ? 'active' : ''}`}
                onClick={() => setLockedItemId(item.id)}
              >
                <img src={resolveAssetUrl(item.image_path)} alt={itemTitle(item)} />
                <span>{itemTitle(item)}</span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="qfmf-section">
        <h3 className="qfmf-suggestions-title">
          {fitData?.style_name || 'Suggestions'}
        </h3>
        {fitData?.explanation && <p className="qfmf-explanation">{fitData.explanation}</p>}
        {loadingSuggestions && <p className="qfmf-muted">Finding matching pieces...</p>}
        {suggestionError && <p className="qfmf-error">{suggestionError}</p>}
        {!loadingSuggestions && !suggestionError && flattenedSuggestions.length === 0 && (
          <p className="qfmf-muted">No suggestions yet.</p>
        )}
        <div className="qfmf-suggestions">
          {flattenedSuggestions.map((entry, idx) => (
            <motion.div
              key={`${entry.item.id}-${entry.category}-${idx}`}
              className="qfmf-suggestion-card"
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.15 }}
            >
              <img src={resolveAssetUrl(entry.item.image_path)} alt={itemTitle(entry.item)} />
              <div className="qfmf-suggestion-meta">
                <span className="qfmf-suggestion-name">{itemTitle(entry.item)}</span>
                <span className="qfmf-suggestion-score">
                  {entry.category} · Match {(entry.score * 100).toFixed(0)}%
                </span>
              </div>
              <button
                type="button"
                className="qfmf-tryon-btn"
                onClick={() => runTryOn(entry.item)}
                disabled={tryOnLoadingId === entry.item.id}
              >
                {tryOnLoadingId === entry.item.id ? 'Generating...' : 'Try On Me'}
              </button>
            </motion.div>
          ))}
        </div>
      </div>

      {(tryOnError || tryOnImageUrl) && (
        <div className="qfmf-result">
          <h3>Your try-on preview</h3>
          {tryOnError && <p className="qfmf-error">{tryOnError}</p>}
          {tryOnImageUrl && (
            <>
              <img src={tryOnImageUrl} alt="Try-on result" className="qfmf-result-img" />
              <p className="qfmf-muted">Preview generated for {tryOnGarmentTitle}</p>
            </>
          )}
        </div>
      )}
    </section>
  );
}
