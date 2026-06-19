import { Shirt } from 'lucide-react';
import type { WardrobeItem } from './types';
import { itemCaption, itemDisplayImagePath, itemTitle, resolveAssetUrl } from './utils';

interface ItemsGridProps {
  items: WardrobeItem[];
  onSelectItem: (id: string) => void;
}

export function ItemsGrid({ items, onSelectItem }: ItemsGridProps) {
  if (!items.length) {
    return (
      <section className="empty-state">
        <Shirt size={32} strokeWidth={1.5} />
        <h3>No items yet</h3>
        <p>Add photos to build your wardrobe.</p>
      </section>
    );
  }

  return (
    <div className="items-grid">
      {items.map((item) => (
        <button
          key={item.id}
          type="button"
          className="grid-cell"
          onClick={() => onSelectItem(item.id)}
        >
          <div className="grid-photo">
            <img src={resolveAssetUrl(itemDisplayImagePath(item))} alt={itemTitle(item)} />
          </div>
          <div className="grid-caption">
            <strong>{itemTitle(item)}</strong>
            <small>{itemCaption(item)}</small>
          </div>
        </button>
      ))}
    </div>
  );
}
