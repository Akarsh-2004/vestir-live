import { useRef, useState } from 'react';
import { MousePointer2 } from 'lucide-react';
import { motion } from 'framer-motion';
import type { PersonPolygon } from '../types';
import { resolveAssetUrl } from '../hooks/useVestirAddon';

interface PersonSelectStageProps {
  imageUrl: string;
  width: number;
  height: number;
  people: PersonPolygon[];
  onSelect: (clickX: number, clickY: number) => void;
  loading: boolean;
}

const polygonPoints = (polygon: number[][]) =>
  polygon.map(([x, y]) => `${x},${y}`).join(' ');

export function PersonSelectStage({
  imageUrl,
  width,
  height,
  people,
  onSelect,
  loading,
}: PersonSelectStageProps) {
  const svgRef = useRef<SVGSVGElement>(null);
  const [hovered, setHovered] = useState<number | null>(null);

  const pointFromClient = (clientX: number, clientY: number) => {
    if (!svgRef.current) return null;
    const point = svgRef.current.createSVGPoint();
    point.x = clientX;
    point.y = clientY;
    const matrix = svgRef.current.getScreenCTM();
    if (!matrix) return null;
    const transformed = point.matrixTransform(matrix.inverse());
    return { x: transformed.x, y: transformed.y };
  };

  const handlePick = (clientX: number, clientY: number) => {
    const pt = pointFromClient(clientX, clientY);
    if (pt && !loading) onSelect(pt.x, pt.y);
  };

  return (
    <motion.section
      className="addon-person-stage"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
    >
      <div className="addon-stage-header section-heading">
        <div>
          <p className="eyebrow">Group photo</p>
          <h3 className="text-h2">Who are we adding?</h3>
        </div>
        <span className="pill">{people.length}</span>
      </div>

      <div
        className="addon-image-frame"
        style={{ aspectRatio: width > 0 && height > 0 ? `${width} / ${height}` : '3 / 4' }}
      >
        <img src={resolveAssetUrl(imageUrl)} alt="Blurred photo — tap a person" />
        <svg
          ref={svgRef}
          className="person-overlay"
          viewBox={`0 0 ${width} ${height}`}
          preserveAspectRatio="xMidYMid meet"
        >
          {people.map((person) => (
            <polygon
              key={person.id}
              points={polygonPoints(person.polygon)}
              className={hovered === person.id ? 'person-poly active' : 'person-poly'}
              onMouseEnter={() => setHovered(person.id)}
              onMouseLeave={() => setHovered(null)}
              onTouchStart={() => setHovered(person.id)}
              onClick={(e) => handlePick(e.clientX, e.clientY)}
              onTouchEnd={(e) => {
                e.preventDefault();
                const touch = e.changedTouches[0];
                if (touch) handlePick(touch.clientX, touch.clientY);
              }}
            />
          ))}
        </svg>
        {!people.length && (
          <div className="empty-overlay">
            <MousePointer2 size={20} />
            No people detected
          </div>
        )}
      </div>

      <p className="addon-person-hint">Tap the outline around the person you want to add to your wardrobe.</p>
    </motion.section>
  );
}
