interface WardrobePillsProps {
  activeId: string;
  wardrobes: { id: string; name: string }[];
  onSelect: (id: string) => void;
}

export function WardrobePills({ activeId, wardrobes, onSelect }: WardrobePillsProps) {
  return (
    <div className="wardrobe-pills scrollbar-hide">
      {wardrobes.map((w) => (
        <button
          key={w.id}
          type="button"
          className={activeId === w.id ? 'wardrobe-pill active' : 'wardrobe-pill'}
          onClick={() => onSelect(w.id)}
        >
          {w.name}
        </button>
      ))}
    </div>
  );
}
