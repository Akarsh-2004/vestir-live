import React, { useState } from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';

interface ColorProfile {
  rgb: number[];
  weight: number;
  oklch: number[];
}

interface WardrobeItem {
  id: string;
  garment_type: string;
  brand?: string;
  subtype?: string;
  colors: ColorProfile[];
  tags: string[];
  image_path: string;
}

interface MannequinStudioProps {
  mannequinUrl: string;
  topsList: WardrobeItem[];
  outerwearList: WardrobeItem[];
  bottomsList: WardrobeItem[];
  shoesList: WardrobeItem[];
  accessoriesList: WardrobeItem[];
  activeTopsIdx: number; setActiveTopsIdx: (i: number) => void;
  activeOuterIdx: number; setActiveOuterIdx: (i: number) => void;
  activeBottomsIdx: number; setActiveBottomsIdx: (i: number) => void;
  activeShoesIdx: number; setActiveShoesIdx: (i: number) => void;
  activeAccessoryIdx: number; setActiveAccessoryIdx: (i: number) => void;
  layerVisibility: Record<string, boolean>;
  fittingOffsets: Record<string, { scale: number, x: number, y: number }>; setFittingOffsets: (v: any) => void;
  calculateOklchHarmony: (items: any[]) => any;
  composerBg: string;
}

const ZONES = [
  { id: 'accessory', label: 'Head Zone (Accessories)', top: '5%', height: '15%' },
  { id: 'top', label: 'Chest Zone (Tops)', top: '20%', height: '25%' },
  { id: 'outerwear', label: 'Torso/Overlay (Outerwear)', top: '20%', height: '40%' },
  { id: 'bottom', label: 'Legs Zone (Bottoms)', top: '45%', height: '35%' },
  { id: 'shoes', label: 'Feet Zone (Shoes)', top: '80%', height: '20%' },
];

export const MannequinStudio: React.FC<MannequinStudioProps> = ({
  mannequinUrl,
  topsList,
  outerwearList,
  bottomsList,
  shoesList,
  accessoriesList,
  activeTopsIdx, setActiveTopsIdx,
  activeOuterIdx, setActiveOuterIdx,
  activeBottomsIdx, setActiveBottomsIdx,
  activeShoesIdx, setActiveShoesIdx,
  activeAccessoryIdx, setActiveAccessoryIdx,
  layerVisibility,
  fittingOffsets, setFittingOffsets,
  calculateOklchHarmony,
  composerBg
}) => {
  const [hoveredZone, setHoveredZone] = useState<string | null>(null);
  const [activeAdjuster, setActiveAdjuster] = useState<string | null>(null);
  const [isDragOver, setIsDragOver] = useState<boolean>(false);

  const getActiveItem = (category: string) => {
    switch(category) {
      case 'top': return activeTopsIdx !== -1 ? topsList[activeTopsIdx] : null;
      case 'outerwear': return activeOuterIdx !== -1 ? outerwearList[activeOuterIdx] : null;
      case 'bottom': return activeBottomsIdx !== -1 ? bottomsList[activeBottomsIdx] : null;
      case 'shoes': return activeShoesIdx !== -1 ? shoesList[activeShoesIdx] : null;
      case 'accessory': return activeAccessoryIdx !== -1 ? accessoriesList[activeAccessoryIdx] : null;
      default: return null;
    }
  };

  const advance = (category: string, delta: number) => {
    const lists: any = { top: topsList, outerwear: outerwearList, bottom: bottomsList, shoes: shoesList, accessory: accessoriesList };
    const list = lists[category];
    const total = list.length;
    if (total === 0) return;
    
    let currentIdx = -1;
    let setIdx: any = () => {};
    
    switch(category) {
      case 'top': currentIdx = activeTopsIdx; setIdx = setActiveTopsIdx; break;
      case 'outerwear': currentIdx = activeOuterIdx; setIdx = setActiveOuterIdx; break;
      case 'bottom': currentIdx = activeBottomsIdx; setIdx = setActiveBottomsIdx; break;
      case 'shoes': currentIdx = activeShoesIdx; setIdx = setActiveShoesIdx; break;
      case 'accessory': currentIdx = activeAccessoryIdx; setIdx = setActiveAccessoryIdx; break;
    }

    const next = currentIdx === -1
      ? (delta > 0 ? 0 : total - 1)
      : (currentIdx + delta + total) % total;
    
    setIdx(next);
  };

  const activeItems = [
    getActiveItem('top'), getActiveItem('outerwear'), 
    getActiveItem('bottom'), getActiveItem('shoes'), getActiveItem('accessory')
  ];
  
  const harmony = calculateOklchHarmony(activeItems);
  const activeCount = activeItems.filter(Boolean).length;

  let archetype = 'Minimalist Canvas';
  let archetypeDesc = 'A well-balanced, clean aesthetic grounded in neutral fits.';
  const allTags = activeItems.filter(Boolean).flatMap((i: any) => i.tags || []);
  if (allTags.includes('denim') || allTags.includes('streetwear')) {
    archetype = 'Modern Streetwear';
    archetypeDesc = 'Relaxed proportions designed for comfort and presence.';
  } else if (allTags.includes('formal') || allTags.includes('classic') || allTags.includes('tailored')) {
    archetype = 'Elevated Classic / Smart-Casual';
    archetypeDesc = 'Sleek structural tailoring meets highly sophisticated coordination.';
  }

  const renderLayer = (category: string, item: WardrobeItem | null, zIndex: number) => {
    if (!layerVisibility[category] || !item) return null;
    
    const offset = fittingOffsets[item.id] || { scale: 100, x: 0, y: 0 };
    
    return (
      <img
        src={`/${item.image_path}`}
        alt={`${category} layer`}
        draggable={false}
        className="absolute inset-0 w-full h-full object-contain pointer-events-none transition-transform duration-200"
        style={{ 
          zIndex, 
          transform: `scale(${offset.scale / 100}) translate(${offset.x}px, ${offset.y}px)` 
        }}
      />
    );
  };

  const updateOffset = (id: string, key: 'scale' | 'x' | 'y', val: number) => {
    setFittingOffsets((prev: any) => ({
      ...prev,
      [id]: { ...(prev[id] || { scale: 100, x: 0, y: 0 }), [key]: val }
    }));
  };

  return (
    <div className="flex flex-col gap-6 w-full">
      <div className="grid grid-cols-1 md:grid-cols-12 gap-6 items-stretch">
        
        {/* LEFT: 1024x1024 Outfit Canvas - Mannequin Studio */}
        <div className="md:col-span-7 flex flex-col gap-3 relative min-h-[500px]">
          <div className="flex items-center justify-between">
            <span className="text-[10px] font-bold tracking-wider text-slate-400 block uppercase">Premium Mannequin Canvas</span>
            <span className="text-[10px] text-violet-400 font-mono font-bold tracking-widest uppercase">Layered Smart Renderer</span>
          </div>
          
          <div className="flex-1 flex justify-center items-start">
            <div
              className={`aspect-[3/4] w-full max-w-[480px] relative rounded-2xl overflow-hidden border transition-all duration-300 ${
                isDragOver 
                  ? 'border-violet-500 ring-2 ring-violet-500/50 bg-violet-500/5 scale-[1.01]' 
                  : 'border-white/10 shadow-[0_18px_60px_rgba(0,0,0,0.4)]'
              }`}
              style={{ backgroundColor: composerBg === 'white' ? '#ffffff' : '#000000' }}
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragOver(true);
              }}
              onDragLeave={() => setIsDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setIsDragOver(false);
                try {
                  const dataStr = e.dataTransfer.getData('text/plain');
                  if (!dataStr) return;
                  const { id, category } = JSON.parse(dataStr);
                  
                  if (category === 'top') {
                    const idx = topsList.findIndex(it => it.id === id);
                    if (idx !== -1) setActiveTopsIdx(idx);
                  } else if (category === 'outerwear') {
                    const idx = outerwearList.findIndex(it => it.id === id);
                    if (idx !== -1) setActiveOuterIdx(idx);
                  } else if (category === 'bottom') {
                    const idx = bottomsList.findIndex(it => it.id === id);
                    if (idx !== -1) setActiveBottomsIdx(idx);
                  } else if (category === 'shoes') {
                    const idx = shoesList.findIndex(it => it.id === id);
                    if (idx !== -1) setActiveShoesIdx(idx);
                  } else if (category === 'accessory') {
                    const idx = accessoriesList.findIndex(it => it.id === id);
                    if (idx !== -1) setActiveAccessoryIdx(idx);
                  }
                } catch (err) {
                  console.error('Failed to handle dropped garment:', err);
                }
              }}
            >
              {/* Base Mannequin */}
              <img
                src={mannequinUrl}
                alt="Mannequin Base"
                className="absolute inset-0 w-full h-full object-contain z-0 pointer-events-none opacity-80"
              />

              {/* Garment Layers stacked by depth */}
              {renderLayer('top', getActiveItem('top'), 10)}
              {renderLayer('bottom', getActiveItem('bottom'), 20)}
              {renderLayer('shoes', getActiveItem('shoes'), 30)}
              {renderLayer('outerwear', getActiveItem('outerwear'), 40)}
              {renderLayer('accessory', getActiveItem('accessory'), 50)}

              {/* Multi-Zone Swiping Interaction Layer */}
              <div className="absolute inset-0 z-50 flex flex-col pointer-events-none">
                {ZONES.map(zone => (
                  <div
                    key={zone.id}
                    className="absolute w-full pointer-events-auto flex items-center justify-between px-2 transition-all duration-300"
                    style={{ top: zone.top, height: zone.height }}
                    onMouseEnter={() => setHoveredZone(zone.id)}
                    onMouseLeave={() => setHoveredZone(null)}
                  >
                    {hoveredZone === zone.id && (
                      <div className="absolute inset-x-0 inset-y-1/4 border-y-2 border-violet-500/50 bg-violet-500/10 shadow-[0_0_15px_rgba(139,92,246,0.3)] animate-pulse pointer-events-none" />
                    )}
                    
                    <button
                      onClick={() => advance(zone.id, -1)}
                      className={`h-10 w-10 rounded-full bg-black/60 border border-white/20 backdrop-blur-md flex items-center justify-center text-white transition-opacity ${hoveredZone === zone.id ? 'opacity-100 hover:bg-violet-600' : 'opacity-0'}`}
                    >
                      <ChevronLeft className="h-5 w-5" />
                    </button>
                    <button
                      onClick={() => advance(zone.id, 1)}
                      className={`h-10 w-10 rounded-full bg-black/60 border border-white/20 backdrop-blur-md flex items-center justify-center text-white transition-opacity ${hoveredZone === zone.id ? 'opacity-100 hover:bg-violet-600' : 'opacity-0'}`}
                    >
                      <ChevronRight className="h-5 w-5" />
                    </button>
                  </div>
                ))}
              </div>

            </div>
          </div>
        </div>

        {/* RIGHT: Editor Panel */}
        <div className="md:col-span-5 flex flex-col gap-4">
          <div className="flex items-center justify-between">
            <span className="text-[10px] font-bold tracking-wider text-slate-400 block uppercase">Fitting Anchors & Intelligence</span>
          </div>

          <div className="flex-1 flex flex-col gap-3 overflow-y-auto pr-1">
            
            {/* Fitting Adjusters */}
            <div className="bg-slate-950/60 border border-white/5 p-4 rounded-xl flex flex-col gap-3">
              <span className="text-xs font-bold text-white mb-1 block">Figma-Style Fitting Adjusters</span>
              {['accessory', 'outerwear', 'top', 'bottom', 'shoes'].map(cat => {
                const item = getActiveItem(cat);
                if (!item) return null;
                const offset = fittingOffsets[item.id] || { scale: 100, x: 0, y: 0 };
                const isExpanded = activeAdjuster === item.id;
                
                return (
                  <div key={item.id} className="border border-white/10 rounded-lg p-2 bg-white/5">
                    <div 
                      className="flex justify-between items-center cursor-pointer select-none"
                      onClick={() => setActiveAdjuster(isExpanded ? null : item.id)}
                    >
                      <span className="text-[11px] font-semibold text-violet-300 capitalize">{cat}: {item.brand || 'Item'}</span>
                      <span className="text-[10px] text-slate-400 font-mono">{isExpanded ? 'Hide' : 'Adjust'}</span>
                    </div>
                    
                    {isExpanded && (
                      <div className="mt-3 flex flex-col gap-2">
                        <div className="flex items-center gap-2">
                          <span className="text-[9px] w-10 text-slate-400">Scale %</span>
                          <input type="range" min="50" max="150" value={offset.scale} onChange={e => updateOffset(item.id, 'scale', Number(e.target.value))} className="flex-1" />
                          <span className="text-[9px] w-6 text-right font-mono">{offset.scale}</span>
                        </div>
                        <div className="flex items-center gap-2">
                          <span className="text-[9px] w-10 text-slate-400">X-Offset</span>
                          <input type="range" min="-100" max="100" value={offset.x} onChange={e => updateOffset(item.id, 'x', Number(e.target.value))} className="flex-1" />
                          <span className="text-[9px] w-6 text-right font-mono">{offset.x}</span>
                        </div>
                        <div className="flex items-center gap-2">
                          <span className="text-[9px] w-10 text-slate-400">Y-Offset</span>
                          <input type="range" min="-100" max="100" value={offset.y} onChange={e => updateOffset(item.id, 'y', Number(e.target.value))} className="flex-1" />
                          <span className="text-[9px] w-6 text-right font-mono">{offset.y}</span>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
              {activeCount === 0 && <span className="text-xs text-slate-500 italic">Select items on mannequin to adjust fitting.</span>}
            </div>

            {/* Style Intelligence Layer */}
            <div className="pt-4 mt-auto">
              <div className="flex items-center gap-4 bg-slate-950/40 p-3.5 rounded-2xl border border-white/5">
                <div className="relative h-14 w-14 flex items-center justify-center shrink-0">
                  <svg className="absolute inset-0 w-full h-full transform -rotate-90">
                    <circle cx="28" cy="28" r="24" className="stroke-slate-800 fill-none" strokeWidth="4" />
                    <circle cx="28" cy="28" r="24" className="fill-none transition-all duration-500" strokeWidth="4" strokeDasharray={150.7} strokeDashoffset={150.7 - (150.7 * harmony.score) / 100} strokeLinecap="round" style={{ stroke: harmony.score >= 90 ? '#10b981' : (harmony.score >= 75 ? '#8b5cf6' : '#ec4899') }} />
                  </svg>
                  <span className="font-mono font-bold text-sm text-white absolute">{harmony.score}%</span>
                </div>
                <div>
                  <span className="text-[8px] font-extrabold uppercase tracking-widest text-slate-500">Color Harmony</span>
                  <h4 className="font-bold text-xs text-slate-200 mt-0.5 truncate max-w-[170px]">{harmony.label}</h4>
                </div>
              </div>
              
              <div className="mt-3 bg-slate-950/40 p-3.5 rounded-2xl border border-white/5">
                <div className="flex items-center gap-2">
                  <span className="px-2 py-0.5 rounded bg-violet-500/10 border border-violet-500/20 text-violet-300 text-[8px] font-extrabold uppercase tracking-wider">
                    Archetype: {archetype}
                  </span>
                  <span className="text-[10px] text-slate-500 font-medium">
                    {activeCount} Layer{activeCount === 1 ? '' : 's'} Equipped
                  </span>
                </div>
                <p className="text-[10px] text-slate-400 mt-1.5 leading-relaxed">
                  {harmony.text} {activeCount >= 2 && archetypeDesc}
                </p>
              </div>
            </div>

          </div>
        </div>

      </div>
    </div>
  );
};
