import { HANDOFF_CATEGORIES, type HandoffCategory } from './utils';

interface CategoryFilterProps {
  active: HandoffCategory;
  onChange: (cat: HandoffCategory) => void;
}

export function CategoryFilter({ active, onChange }: CategoryFilterProps) {
  return (
    <div className="category-filter scrollbar-hide">
      {HANDOFF_CATEGORIES.map((cat) => (
        <button
          key={cat}
          type="button"
          className={active === cat ? 'category-chip active' : 'category-chip'}
          onClick={() => onChange(cat)}
        >
          {cat}
        </button>
      ))}
    </div>
  );
}
