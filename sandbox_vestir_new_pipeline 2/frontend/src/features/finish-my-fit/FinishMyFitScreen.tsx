/**
 * Finish My Fit — chefic-style proportional canvas + OKLCH-ranked drawer.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowLeft,
  Check,
  Loader2,
  Shirt,
  Shuffle,
  Lock,
  Unlock,
  Trash2,
  Move,
  Save,
} from 'lucide-react';
import { AnimatePresence, motion, type PanInfo } from 'framer-motion';
import type { WardrobeItem } from '../wardrobe/types';
import type { DraftSavedOutfit, LayerOffset } from '../wardrobe/outfitsStorage';
import {
  buildClosetIndex,
  findComposerItem,
  resolveComposerSlot,
  toComposerItem,
  type ComposerItem,
} from './closetIndex';
import {
  SLOT_ORDER,
  SLOT_LABELS,
  computeLayerBox,
  type Slot,
} from './slotProfiles';
import { CanvasGarmentLayer } from './CanvasGarmentLayer';
import { DrawerCandidateTile } from './DrawerCandidateTile';
import { garmentDisplayUrl } from './garmentUrls';
import {
  fetchFinishFit,
  fetchRankScores,
  getCachedFinishFit,
  getCachedRankScores,
  type FinishFitCachedResponse,
  type RankCandidateCached,
} from './finishFitCache';
import { preloadImages, isImagePreloaded } from './imagePreload';
import { CHEFIC_SPRING } from './motion';
import './finish-my-fit.css';

interface SuggestionEntry {
  item: WardrobeItem;
  score: number;
  points?: number;
  guidance_label?: string;
  guidance_tier?: 'strong' | 'works' | 'care';
  guidance_color?: string;
}

interface RankCandidate extends SuggestionEntry {
  slot?: Slot;
}

type DrawerFilter = 'all' | Slot;

const GUIDANCE_COLOR: Record<string, string> = {
  strong: 'var(--success)',
  works: 'var(--warning)',
  care: 'var(--destructive)',
};

const ANCHOR_BORDER = 'var(--foreground)';

function layerGuideColor(
  itemId: string,
  lockedItemId: string,
  scoreMap: Map<string, SuggestionEntry>,
): string {
  if (itemId === lockedItemId) return ANCHOR_BORDER;
  const score = scoreMap.get(itemId);
  return score?.guidance_color ?? GUIDANCE_COLOR[score?.guidance_tier ?? 'works'];
}

function initSlotsFromFit(
  fit: FinishFitCachedResponse,
  lockedItemId: string,
  closetItems: WardrobeItem[],
): Partial<Record<Slot, ComposerItem>> {
  const index = buildClosetIndex(closetItems);
  const lockedCat = resolveComposerSlot(fit.locked_item);
  const initialSlots: Partial<Record<Slot, ComposerItem>> = {};

  const lockedComposerItem = findComposerItem(index, lockedItemId, lockedCat);
  if (lockedCat && lockedComposerItem) {
    initialSlots[lockedCat] = lockedComposerItem;
  } else if (lockedCat) {
    initialSlots[lockedCat] = toComposerItem(fit.locked_item, lockedCat);
  }

  for (const [cat, suggestions] of Object.entries(fit.suggestions)) {
    const slot = cat as Slot;
    if (!SLOT_ORDER.includes(slot) || slot === lockedCat) continue;
    const top = suggestions[0];
    if (!top) continue;
    const composer =
      findComposerItem(index, top.item.id, slot)
      ?? toComposerItem(top.item, slot);
    initialSlots[slot] = composer;
  }

  return initialSlots;
}

interface FinishMyFitScreenProps {
  lockedItemId: string;
  closetItems: WardrobeItem[];
  onBack: () => void;
  onSaveOutfit: (draft: DraftSavedOutfit) => void;
}

export function FinishMyFitScreen({ lockedItemId, closetItems, onBack, onSaveOutfit }: FinishMyFitScreenProps) {
  const cachedFit = getCachedFinishFit(lockedItemId);
  const [fitData, setFitData] = useState<FinishFitCachedResponse | null>(cachedFit);
  const closet = useMemo(() => buildClosetIndex(closetItems), [closetItems]);
  const [loading, setLoading] = useState(!cachedFit);
  const [error, setError] = useState<string | null>(null);
  const [slots, setSlots] = useState<Partial<Record<Slot, ComposerItem>>>(() =>
    cachedFit ? initSlotsFromFit(cachedFit, lockedItemId, closetItems) : {},
  );
  const [activeSlot, setActiveSlot] = useState<Slot | null>(() => {
    if (!cachedFit) return null;
    return _firstComplementSlot(resolveComposerSlot(cachedFit.locked_item));
  });
  const [drawerFilter, setDrawerFilter] = useState<DrawerFilter>(() => {
    if (!cachedFit) return 'all';
    const complement = _firstComplementSlot(resolveComposerSlot(cachedFit.locked_item));
    return complement ?? 'all';
  });
  const [drawerCandidates, setDrawerCandidates] = useState<RankCandidateCached[]>([]);
  const [drawerLoading, setDrawerLoading] = useState(false);
  const [selectedLayerId, setSelectedLayerId] = useState<string | null>(lockedItemId);
  const [lockedItemIds, setLockedItemIds] = useState<string[]>([lockedItemId]);
  const [isMoveMode, setIsMoveMode] = useState(false);
  const [layerOffsets, setLayerOffsets] = useState<Record<string, LayerOffset>>({});
  const [layerScales, setLayerScales] = useState<Record<string, number>>({});
  const [replacedAnchorSlots, setReplacedAnchorSlots] = useState<Slot[]>([]);
  const [toast, setToast] = useState<string | null>(null);
  const [canvasSize, setCanvasSize] = useState({ width: 0, height: 0 });
  const [layersReady, setLayersReady] = useState(false);
  const canvasStageRef = useRef<HTMLDivElement>(null);
  const drawerScrollRef = useRef<HTMLDivElement>(null);
  const toastTimer = useRef<number | null>(null);
  const dragBaseRef = useRef<LayerOffset | null>(null);
  const hadCacheOnMount = useRef(Boolean(cachedFit));

  const slotSignature = useMemo(
    () => SLOT_ORDER.map((s) => slots[s]?.id ?? '').join('|'),
    [slots],
  );

  const selectedIds = useMemo(
    () =>
      SLOT_ORDER.map((s) => slots[s]?.id).filter((id): id is string => Boolean(id && id !== lockedItemId)),
    [slots, lockedItemId],
  );

  const scoreMap = useMemo(() => {
    const map = new Map<string, SuggestionEntry>();
    if (fitData) {
      for (const list of Object.values(fitData.suggestions)) {
        for (const entry of list) {
          map.set(entry.item.id, entry);
        }
      }
    }
    for (const c of drawerCandidates) {
      map.set(c.item.id, c);
    }
    return map;
  }, [fitData, drawerCandidates]);

  const selectedSlot = useMemo(
    () => SLOT_ORDER.find((slot) => slots[slot]?.id === selectedLayerId) ?? null,
    [slots, selectedLayerId],
  );
  const isSelectedLocked = selectedLayerId ? lockedItemIds.includes(selectedLayerId) : false;

  const showToast = useCallback((message: string) => {
    setToast(message);
    if (toastTimer.current) window.clearTimeout(toastTimer.current);
    toastTimer.current = window.setTimeout(() => setToast(null), 1500);
  }, []);

  const drawerEntries = useMemo((): RankCandidate[] => {
    const filterSlot: Slot | null = drawerFilter === 'all' ? null : drawerFilter;
    const composers = filterSlot
      ? closet.bySlot[filterSlot]
      : SLOT_ORDER.flatMap((s) => closet.bySlot[s]);
    const rankById = new Map(drawerCandidates.map((c) => [c.item.id, c]));

    const merged: RankCandidate[] = [];
    for (const composer of composers) {
      const row = closet.byId.get(composer.id);
      if (!row) continue;
      const ranked = rankById.get(composer.id);
      if (ranked) {
        merged.push({ ...ranked, slot: (ranked.slot ?? row.slot) as Slot });
        continue;
      }
      merged.push({
        item: row.item,
        score: 0.4,
        points: 50,
        guidance_tier: 'works',
        guidance_color: GUIDANCE_COLOR.works,
        guidance_label: 'In closet',
        slot: row.slot,
      });
    }
    merged.sort((a, b) => (b.points ?? 0) - (a.points ?? 0));
    return merged;
  }, [closet, drawerFilter, drawerCandidates]);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      if (!hadCacheOnMount.current) setLoading(true);
      setError(null);
      try {
        const fit = await fetchFinishFit(lockedItemId);
        if (cancelled) return;
        if (!fit) throw new Error('Could not load suggestions');

        setFitData(fit);

        if (!hadCacheOnMount.current) {
          const initialSlots = initSlotsFromFit(fit, lockedItemId, closetItems);
          const firstComplement = _firstComplementSlot(resolveComposerSlot(fit.locked_item));
          setSlots(initialSlots);
          setActiveSlot(firstComplement);
          setDrawerFilter(firstComplement ?? 'all');
          setSelectedLayerId(lockedItemId);
          setLockedItemIds([lockedItemId]);
          setLayerOffsets({});
          setLayerScales({});
          setReplacedAnchorSlots([]);
          setIsMoveMode(false);
          showToast('Locked: stays in place when shuffling');
        }
      } catch (err) {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Load failed');
      } finally {
        if (!cancelled) setLoading(false);
      }
    })();
    return () => { cancelled = true; };
  }, [lockedItemId, closetItems, showToast]);

  useEffect(
    () => () => {
      if (toastTimer.current) window.clearTimeout(toastTimer.current);
    },
    [],
  );

  useEffect(() => {
    const node = canvasStageRef.current;
    if (!node) return;
    const ro = new ResizeObserver(([entry]) => {
      setCanvasSize({
        width: entry.contentRect.width,
        height: entry.contentRect.height,
      });
    });
    ro.observe(node);
    return () => ro.disconnect();
  }, [loading, fitData]);

  const garmentUrls = useMemo(
    () => SLOT_ORDER.filter((s) => slots[s]).map((s) => garmentDisplayUrl(slots[s]!)),
    [slots],
  );

  useEffect(() => {
    let cancelled = false;
    if (garmentUrls.length === 0) {
      setLayersReady(true);
      return;
    }
    setLayersReady(false);
    void preloadImages(garmentUrls).then(() => {
      if (!cancelled) setLayersReady(true);
    });
    return () => { cancelled = true; };
  }, [garmentUrls.join('|')]);

  useEffect(() => {
    if (!fitData || loading) return;

    const cached = getCachedRankScores(lockedItemId, selectedIds);
    if (cached) {
      setDrawerCandidates(cached);
      return;
    }

    let cancelled = false;
    setDrawerLoading(true);
    void fetchRankScores(lockedItemId, selectedIds)
      .then((rows) => {
        if (!cancelled) setDrawerCandidates(rows);
      })
      .finally(() => {
        if (!cancelled) setDrawerLoading(false);
      });

    return () => { cancelled = true; };
  }, [fitData, loading, lockedItemId, slotSignature, selectedIds, slots]);

  const lockedSlot: Slot | null = fitData ? resolveComposerSlot(fitData.locked_item) : null;

  const targetSlotForPick = useCallback(
    (entry: RankCandidate): Slot => {
      if (drawerFilter !== 'all') return drawerFilter;
      return (
        closet.byId.get(entry.item.id)?.slot
        ?? resolveComposerSlot(entry.item)
        ?? entry.slot
        ?? activeSlot
        ?? 'top'
      );
    },
    [closet, drawerFilter, activeSlot],
  );

  const cycleSlot = useMemo((): Slot | null => {
    if (drawerFilter !== 'all') return drawerFilter;
    return activeSlot ?? selectedSlot ?? _firstComplementSlot(lockedSlot);
  }, [drawerFilter, activeSlot, selectedSlot, lockedSlot]);

  const cyclePool = useMemo((): RankCandidate[] => {
    if (!cycleSlot) return [];
    return drawerEntries.filter((entry) => targetSlotForPick(entry) === cycleSlot);
  }, [drawerEntries, cycleSlot, targetSlotForPick]);

  const cycleIndex = useMemo(() => {
    if (!cycleSlot) return -1;
    const currentId = slots[cycleSlot]?.id;
    if (!currentId) return 0;
    const idx = cyclePool.findIndex((e) => e.item.id === currentId);
    return idx >= 0 ? idx : 0;
  }, [cyclePool, cycleSlot, slots]);

  const scrollDrawerToItem = useCallback((itemId: string) => {
    const root = drawerScrollRef.current;
    if (!root) return;
    const tile = root.querySelector<HTMLElement>(`[data-candidate-id="${itemId}"]`);
    tile?.scrollIntoView({ behavior: 'smooth', inline: 'center', block: 'nearest' });
  }, []);

  const placeCandidate = useCallback((entry: RankCandidate, slot: Slot, options?: { quiet?: boolean }) => {
    const composer =
      findComposerItem(closet, entry.item.id, slot) ?? toComposerItem(entry.item, slot);
    const current = slots[slot];
    if (current && current.id !== composer.id && lockedItemIds.includes(current.id)) {
      const isLockedAnchor =
        slot === lockedSlot && current.id === lockedItemId && !replacedAnchorSlots.includes(slot);
      if (!isLockedAnchor) {
        setSelectedLayerId(current.id);
        showToast(`Unlock ${SLOT_LABELS[slot]} before replacing`);
        return;
      }
    }

    setSlots((prev) => ({ ...prev, [slot]: composer }));
    setActiveSlot(slot);
    setDrawerFilter(slot);
    setSelectedLayerId(composer.id);
    if (!options?.quiet) showToast(`Added to ${SLOT_LABELS[slot]}`);
    if (slot === lockedSlot) {
      if (composer.id === lockedItemId) {
        setReplacedAnchorSlots((prev) => prev.filter((v) => v !== slot));
      } else {
        setReplacedAnchorSlots((prev) => (prev.includes(slot) ? prev : [...prev, slot]));
        setLockedItemIds((prev) => prev.filter((id) => id !== lockedItemId));
      }
    }
  }, [closet, slots, lockedItemIds, lockedSlot, lockedItemId, replacedAnchorSlots, showToast]);

  const cycleItem = useCallback(
    (direction: 1 | -1) => {
      const slot = cycleSlot;
      if (!slot) {
        showToast('Pick a category (Top, Shoes…) to browse');
        return;
      }
      if (cyclePool.length === 0) {
        showToast(`No ${SLOT_LABELS[slot].toLowerCase()} in closet`);
        return;
      }
      const current = slots[slot];
      if (current && lockedItemIds.includes(current.id)) {
        const isLockedAnchor =
          slot === lockedSlot && current.id === lockedItemId && !replacedAnchorSlots.includes(slot);
        if (!isLockedAnchor) {
          showToast(`Unlock ${SLOT_LABELS[slot]} before changing`);
          return;
        }
      }
      const base = cycleIndex >= 0 ? cycleIndex : 0;
      const nextIdx = (base + direction + cyclePool.length) % cyclePool.length;
      const entry = cyclePool[nextIdx];
      if (!entry) return;
      placeCandidate(entry, slot, { quiet: true });
      showToast(`${SLOT_LABELS[slot]} · ${nextIdx + 1} of ${cyclePool.length}`);
      scrollDrawerToItem(entry.item.id);
    },
    [
      cycleSlot,
      cyclePool,
      cycleIndex,
      slots,
      lockedItemIds,
      lockedSlot,
      lockedItemId,
      replacedAnchorSlots,
      placeCandidate,
      showToast,
      scrollDrawerToItem,
    ],
  );

  const handleShuffle = () => cycleItem(1);

  const handleToggleLock = () => {
    if (!selectedLayerId) {
      showToast('Tap a piece first');
      return;
    }
    setLockedItemIds((prev) => {
      if (prev.includes(selectedLayerId)) {
        showToast('Unlocked');
        return prev.filter((id) => id !== selectedLayerId);
      }
      showToast('Locked: stays in place when shuffling');
      return [...prev, selectedLayerId];
    });
  };

  const handleRemoveSelected = () => {
    if (!selectedLayerId || !selectedSlot) {
      showToast('Tap a piece first');
      return;
    }
    if (lockedItemIds.includes(selectedLayerId)) {
      showToast('Unlock before removing');
      return;
    }
    const isPrimaryAnchor =
      selectedSlot === lockedSlot &&
      selectedLayerId === lockedItemId &&
      !replacedAnchorSlots.includes(selectedSlot);
    if (isPrimaryAnchor) {
      showToast('Starter piece stays attached');
      return;
    }

    setSlots((prev) => {
      const next = { ...prev };
      if (selectedSlot === lockedSlot && replacedAnchorSlots.includes(selectedSlot)) {
        const fallback = findComposerItem(closet, lockedItemId, selectedSlot);
        if (fallback) {
          next[selectedSlot] = fallback;
          setSelectedLayerId(fallback.id);
          setReplacedAnchorSlots((cur) => cur.filter((v) => v !== selectedSlot));
          setLockedItemIds((cur) => (cur.includes(fallback.id) ? cur : [...cur, fallback.id]));
        } else {
          delete next[selectedSlot];
          setSelectedLayerId(null);
        }
      } else {
        delete next[selectedSlot];
        setSelectedLayerId(lockedItemId);
      }
      return next;
    });
    setLayerOffsets((prev) => {
      const next = { ...prev };
      delete next[selectedLayerId];
      return next;
    });
    showToast('Removed');
  };

  const selectLayer = useCallback((slot: Slot, itemId: string) => {
    setSelectedLayerId(itemId);
    setActiveSlot(slot);
    setDrawerFilter(slot);
  }, []);

  const handleLayerDragStart = (itemId: string) => {
    dragBaseRef.current = layerOffsets[itemId] || { x: 0, y: 0 };
  };

  const handleLayerDrag = (itemId: string, info: PanInfo) => {
    if (!isMoveMode || selectedLayerId !== itemId || lockedItemIds.includes(itemId)) return;
    const base = dragBaseRef.current ?? layerOffsets[itemId] ?? { x: 0, y: 0 };
    setLayerOffsets((cur) => ({
      ...cur,
      [itemId]: { x: base.x + info.offset.x, y: base.y + info.offset.y },
    }));
  };

  const handleLayerDragEnd = () => {
    dragBaseRef.current = null;
  };

  const handleSave = () => {
    const slotIds: Partial<Record<Slot, string>> = {};
    for (const slot of SLOT_ORDER) {
      const id = slots[slot]?.id;
      if (id) slotIds[slot] = id;
    }
    const filledSlots = Object.keys(slotIds).length;
    if (filledSlots < 2) {
      showToast('Add at least one matching piece before saving');
      return;
    }
    onSaveOutfit({
      name: fitData?.style_name || 'Saved outfit',
      styleName: fitData?.style_name,
      lockedItemId,
      slots: slotIds,
      offsets: layerOffsets,
      scales: layerScales,
    });
    onBack();
  };

  if (loading) {
    return (
      <section className="fmf-screen">
        <header className="fmf-header">
          <button type="button" className="icon-button" onClick={onBack}><ArrowLeft size={18} /></button>
          <span className="fmf-header-title">Finish My Fit</span>
        </header>
        <div className="fmf-loading">
          <motion.div
            className="fmf-loading-orb"
            animate={{ scale: [1, 1.15, 1], opacity: [0.5, 0.9, 0.5] }}
            transition={{ duration: 1.6, repeat: Infinity, ease: 'easeInOut' }}
          >
            <Loader2 size={30} className="spin" />
          </motion.div>
          <p>Finding your perfect outfit…</p>
          <div className="fmf-loading-skeleton" aria-hidden>
            <span /><span /><span />
          </div>
        </div>
      </section>
    );
  }

  if (error || !fitData) {
    return (
      <section className="fmf-screen">
        <header className="fmf-header">
          <button type="button" className="icon-button" onClick={onBack}><ArrowLeft size={18} /></button>
          <span className="fmf-header-title">Finish My Fit</span>
        </header>
        <div className="fmf-loading">
          <p className="fmf-error">{error || 'No suggestions found'}</p>
          <button type="button" className="secondary-button" onClick={onBack}>Back to wardrobe</button>
        </div>
      </section>
    );
  }

  const activeLayers = SLOT_ORDER
    .filter((s) => slots[s])
    .map((s) => ({ slot: s, item: slots[s]! }));
  const hasOutfit = activeLayers.length > 0;
  const drawerSlots: DrawerFilter[] = ['all', ...SLOT_ORDER.filter((s) => s !== lockedSlot)];

  return (
    <section className="fmf-screen">
      <header className="fmf-header">
        <button type="button" className="icon-button" onClick={onBack} aria-label="Back">
          <ArrowLeft size={18} />
        </button>
        <div className="fmf-header-center">
          <span className="fmf-header-title">Finish My Fit</span>
          {fitData.style_name && <span className="fmf-style-name">{fitData.style_name}</span>}
        </div>
        <button type="button" className="fmf-header-save" onClick={handleSave} aria-label="Save outfit">
          <Check size={16} strokeWidth={3} />
        </button>
      </header>

      <div className="fmf-main">
        <div className="fmf-canvas-stage">
          <div className="fmf-canvas" ref={canvasStageRef}>
            {hasOutfit ? (
              activeLayers.map(({ slot, item }) => {
                const guide = layerGuideColor(item.id, lockedItemId, scoreMap);
                const isSelected = selectedLayerId === item.id;
                const isLocked = lockedItemIds.includes(item.id);
                const offset = layerOffsets[item.id] || { x: 0, y: 0 };
                const canDrag = isMoveMode && isSelected && !isLocked;
                const sizeScale = layerScales[item.id] ?? 1;
                const score = scoreMap.get(item.id);
                const src = garmentDisplayUrl(item);
                const imageReady = layersReady || isImagePreloaded(src);
                const boxStyle = computeLayerBox(
                  slot,
                  canvasSize.width,
                  canvasSize.height,
                  offset,
                  sizeScale,
                  isSelected ? 20 : 0,
                );

                return (
                  <CanvasGarmentLayer
                    key={`${slot}-${item.id}`}
                    slot={slot}
                    imageUrl={src}
                    imageReady={imageReady}
                    guideColor={guide}
                    isSelected={isSelected}
                    isLocked={isLocked}
                    canDrag={canDrag}
                    points={score?.points}
                    showScore={item.id !== lockedItemId}
                    boxStyle={boxStyle}
                    dragConstraintsRef={canvasStageRef}
                    onSelect={() => selectLayer(slot, item.id)}
                    onDragStart={() => handleLayerDragStart(item.id)}
                    onDrag={(info) => handleLayerDrag(item.id, info)}
                    onDragEnd={handleLayerDragEnd}
                    onLockedMoveAttempt={() => {
                      if (isMoveMode && isLocked) showToast('Unlock to move this piece');
                    }}
                  />
                );
              })
            ) : (
              <div className="fmf-canvas-empty">
                <Shirt size={40} style={{ opacity: 0.3 }} />
                <span>Pick pieces from the drawer</span>
              </div>
            )}
          </div>

          <div className="fmf-canvas-tools" aria-label="Canvas actions">
            <button type="button" className="fmf-tool-btn" onClick={handleSave} aria-label="Save outfit">
              <Save size={18} />
            </button>
            <button
              type="button"
              className={`fmf-tool-btn ${isMoveMode ? 'fmf-tool-btn--active' : ''}`}
              onClick={() => {
                setIsMoveMode((prev) => {
                  const next = !prev;
                  showToast(next ? 'Move mode on' : 'Move mode off');
                  return next;
                });
              }}
              aria-label="Move mode"
            >
              <Move size={18} />
            </button>
            <button
              type="button"
              className={`fmf-tool-btn ${isSelectedLocked ? 'fmf-tool-btn--active' : ''}`}
              onClick={handleToggleLock}
              aria-label={isSelectedLocked ? 'Unlock' : 'Lock'}
            >
              {isSelectedLocked ? <Lock size={18} /> : <Unlock size={18} />}
            </button>
            <button
              type="button"
              className="fmf-tool-btn"
              onClick={handleShuffle}
              aria-label="Next item in category"
              title="Next item"
            >
              <Shuffle size={18} />
            </button>
            <button type="button" className="fmf-tool-btn" onClick={handleRemoveSelected} aria-label="Remove">
              <Trash2 size={18} />
            </button>
          </div>

          <AnimatePresence>
            {toast && (
              <motion.div
                key={toast}
                className="fmf-toast fmf-toast--canvas"
                initial={{ opacity: 0, y: -10, scale: 0.92 }}
                animate={{ opacity: 1, y: 0, scale: 1 }}
                exit={{ opacity: 0, y: -8, scale: 0.95 }}
                transition={CHEFIC_SPRING}
              >
                {toast}
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        <div className="fmf-drawer">
          <div className="fmf-drawer-handle" aria-hidden />
          <div className="fmf-drawer-chips">
            {drawerSlots.map((chip) => (
              <button
                key={chip}
                type="button"
                className={`fmf-chip ${drawerFilter === chip ? 'fmf-chip--active' : ''}`}
                onClick={() => {
                  setDrawerFilter(chip);
                  if (chip !== 'all') setActiveSlot(chip);
                }}
              >
                {chip === 'all' ? 'All' : SLOT_LABELS[chip]}
              </button>
            ))}
          </div>
          <div className="fmf-drawer-scroll" ref={drawerScrollRef}>
            {drawerLoading && drawerCandidates.length === 0 && (
              <p className="fmf-drawer-loading">Updating matches…</p>
            )}
            {!drawerLoading && drawerEntries.length === 0 && (
              <p className="fmf-drawer-empty">
                {closetItems.length === 0
                  ? 'Wardrobe is loading… open Finish My Fit again in a moment.'
                  : 'No items in this category'}
              </p>
            )}
            {drawerEntries.map((entry) => {
              const slot = targetSlotForPick(entry);
              const color = entry.guidance_color ?? GUIDANCE_COLOR[entry.guidance_tier ?? 'works'];
              const isPlaced = slots[slot]?.id === entry.item.id;
              const isCurrent = cycleSlot === slot && slots[slot]?.id === entry.item.id;
              return (
                <DrawerCandidateTile
                  key={`${entry.item.id}-${slot}`}
                  entry={entry}
                  slot={slot}
                  color={color}
                  isPlaced={isPlaced}
                  isCurrent={isCurrent}
                  onPick={() => placeCandidate(entry, targetSlotForPick(entry))}
                />
              );
            })}
          </div>
        </div>
      </div>
    </section>
  );
}

function _firstComplementSlot(locked: Slot | null): Slot | null {
  if (!locked) return SLOT_ORDER[0];
  const idx = SLOT_ORDER.indexOf(locked);
  return SLOT_ORDER[(idx + 1) % SLOT_ORDER.length] ?? null;
}
