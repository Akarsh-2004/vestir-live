import { Layers, Trash2 } from 'lucide-react';
import type { SavedOutfit } from './outfitsStorage';
import type { WardrobeItem } from './types';

interface OutfitsGridProps {
  outfits: SavedOutfit[];
  items: WardrobeItem[];
  onDeleteOutfit: (id: string) => void;
}

const SLOT_ORDER = ['hat', 'top', 'bottom', 'shoes'] as const;

export function OutfitsGrid({ outfits, items, onDeleteOutfit }: OutfitsGridProps) {
  const itemsById = new Map(items.map((item) => [item.id, item]));

  if (!outfits.length) {
    return (
      <section className="empty-state">
        <Layers size={32} strokeWidth={1.5} />
        <h3>No outfits yet</h3>
        <p>Save a fit from Finish My Fit and it will appear here.</p>
      </section>
    );
  }

  return (
    <section className="outfits-grid">
      {outfits.map((outfit) => {
        const slotTitles = SLOT_ORDER
          .map((slot) => {
            const id = outfit.slots[slot];
            if (!id) return null;
            const item = itemsById.get(id);
            return item ? `${item.brand || ''} ${item.subtype || item.garment_type}`.trim() : id;
          })
          .filter(Boolean) as string[];

        const title = outfit.styleName || outfit.name || 'Saved outfit';
        const dateText = new Date(outfit.createdAt).toLocaleDateString();

        return (
          <article key={outfit.id} className="outfit-card">
            <div className="outfit-card-head">
              <div>
                <h3>{title}</h3>
                <p>{dateText}</p>
              </div>
              <button
                type="button"
                className="icon-button"
                aria-label="Delete outfit"
                onClick={() => onDeleteOutfit(outfit.id)}
              >
                <Trash2 size={14} />
              </button>
            </div>
            <p className="outfit-card-meta">{slotTitles.join(' · ') || 'No items linked'}</p>
          </article>
        );
      })}
    </section>
  );
}
