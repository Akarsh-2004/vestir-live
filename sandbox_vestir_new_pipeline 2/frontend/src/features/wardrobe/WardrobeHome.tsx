import { useMemo, useState } from 'react';
import { motion } from 'framer-motion';
import { Plus, Search, Settings } from 'lucide-react';
import { AnimatePresence } from 'framer-motion';
import { AddItemsSheet } from './AddItemsSheet';
import { CategoryFilter } from './CategoryFilter';
import { ItemsGrid } from './ItemsGrid';
import { OutfitsGrid } from './OutfitsGrid';
import { WardrobePills } from './WardrobePills';
import type { Wardrobe } from '../settings/types';
import type { WardrobeItem } from './types';
import type { SavedOutfit } from './outfitsStorage';
import { itemMatchesCategory, itemTitle, type HandoffCategory } from './utils';
import './vestir-home.css';

interface WardrobeHomeProps {
  items: WardrobeItem[];
  outfits: SavedOutfit[];
  wardrobes: Wardrobe[];
  activeWardrobeId: string;
  onSelectWardrobe: (id: string) => void;
  onSelectItem: (id: string) => void;
  onDeleteOutfit: (id: string) => void;
  onAddPhotos: (files?: File[]) => void;
  onStartLiveScan?: () => void;
  onOpenSettings: () => void;
}

export function WardrobeHome({
  items,
  outfits,
  wardrobes,
  activeWardrobeId,
  onSelectWardrobe,
  onSelectItem,
  onDeleteOutfit,
  onAddPhotos,
  onStartLiveScan,
  onOpenSettings,
}: WardrobeHomeProps) {
  const [activeView, setActiveView] = useState<'items' | 'outfits'>('items');
  const [activeCategory, setActiveCategory] = useState<HandoffCategory>('All');
  const [searchOpen, setSearchOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [sheetOpen, setSheetOpen] = useState(false);

  const filteredItems = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return items.filter((item) => {
      if (!itemMatchesCategory(item, activeCategory)) return false;
      if (!q) return true;
      const haystack = [
        itemTitle(item),
        item.material,
        item.pattern,
        item.style,
        item.garment_type,
        item.subtype,
        ...(item.tags || []),
      ]
        .filter(Boolean)
        .join(' ')
        .toLowerCase();
      return haystack.includes(q);
    });
  }, [items, activeCategory, searchQuery]);

  return (
    <section className="wardrobe-home">
      <header className="home-header">
        <button type="button" className="icon-button" aria-label="Settings" onClick={onOpenSettings}>
          <Settings size={16} />
        </button>
        <div className="wordmark">VESTIR</div>
        <button
          type="button"
          className="icon-button"
          aria-label="Search"
          onClick={() => setSearchOpen((v) => !v)}
        >
          <Search size={16} />
        </button>
      </header>

      <AnimatePresence>
        {searchOpen && (
          <motion.div
            className="search-panel"
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2 }}
          >
            <input
              className="search-input"
              placeholder="Search items..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
            />
          </motion.div>
        )}
      </AnimatePresence>

      <WardrobePills
        activeId={activeWardrobeId}
        wardrobes={wardrobes}
        onSelect={onSelectWardrobe}
      />

      <div className="view-toggle">
        <button
          type="button"
          className={activeView === 'items' ? 'view-toggle-btn active' : 'view-toggle-btn'}
          onClick={() => setActiveView('items')}
        >
          Items
          {activeView === 'items' && <motion.span layoutId="view-underline" className="view-underline" />}
        </button>
        <button
          type="button"
          className={activeView === 'outfits' ? 'view-toggle-btn active' : 'view-toggle-btn'}
          onClick={() => setActiveView('outfits')}
        >
          Outfits
          {activeView === 'outfits' && <motion.span layoutId="view-underline" className="view-underline" />}
        </button>
      </div>

      <CategoryFilter active={activeCategory} onChange={setActiveCategory} />

      <div className="home-content">
        {activeView === 'items' ? (
          <ItemsGrid items={filteredItems} onSelectItem={onSelectItem} />
        ) : (
          <OutfitsGrid outfits={outfits} items={items} onDeleteOutfit={onDeleteOutfit} />
        )}
      </div>

      {activeView === 'items' && (
        <button
          type="button"
          className="fab"
          aria-label="Add items"
          onClick={() => setSheetOpen(true)}
        >
          <Plus size={22} />
        </button>
      )}

      <AddItemsSheet
        open={sheetOpen}
        onClose={() => setSheetOpen(false)}
        onFilesSelected={(files) => onAddPhotos(files)}
        onStartLiveScan={onStartLiveScan}
      />
    </section>
  );
}
