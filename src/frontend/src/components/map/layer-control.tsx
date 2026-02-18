'use client';

import { useState } from 'react';
import { Layers, Eye, EyeOff } from 'lucide-react';
import { cn } from '@/lib/utils';

interface Layer {
  id: string;
  label: string;
  color: string;
  enabled: boolean;
}

const defaultLayers: Layer[] = [
  { id: 'satellite', label: 'Satellite Imagery', color: '#22c55e', enabled: true },
  { id: 'sensors', label: 'Sensor Network', color: '#0ea5e9', enabled: true },
  { id: 'predictions', label: 'Prediction Overlay', color: '#a855f7', enabled: false },
  { id: 'heatmap', label: 'AQI Heatmap', color: '#ef4444', enabled: false },
  { id: 'biodiversity', label: 'Biodiversity Zones', color: '#eab308', enabled: false },
  { id: 'ocean', label: 'Ocean Temperature', color: '#06b6d4', enabled: false },
];

interface LayerControlProps {
  onLayerToggle?: (layerId: string, enabled: boolean) => void;
}

export function LayerControl({ onLayerToggle }: LayerControlProps) {
  const [layers, setLayers] = useState(defaultLayers);
  const [expanded, setExpanded] = useState(true);

  const toggleLayer = (layerId: string) => {
    setLayers((prev) =>
      prev.map((l) =>
        l.id === layerId ? { ...l, enabled: !l.enabled } : l
      )
    );
    const layer = layers.find((l) => l.id === layerId);
    if (layer) {
      onLayerToggle?.(layerId, !layer.enabled);
    }
  };

  return (
    <div className="rounded-xl border border-gray-700 bg-gray-900/95 backdrop-blur-sm">
      <button
        onClick={() => setExpanded(!expanded)}
        className="flex w-full items-center gap-2 px-4 py-3 text-sm font-semibold text-gray-200"
      >
        <Layers className="h-4 w-4 text-gray-400" />
        <span>Layers</span>
        <span className="ml-auto text-xs text-gray-500">
          {layers.filter((l) => l.enabled).length}/{layers.length}
        </span>
      </button>

      {expanded && (
        <div className="border-t border-gray-800 px-2 py-2">
          {layers.map((layer) => (
            <button
              key={layer.id}
              onClick={() => toggleLayer(layer.id)}
              className={cn(
                'flex w-full items-center gap-2.5 rounded-lg px-2 py-2 text-left text-sm transition-colors',
                layer.enabled
                  ? 'text-gray-200'
                  : 'text-gray-500 hover:text-gray-400'
              )}
            >
              <div
                className="h-3 w-3 rounded-full"
                style={{
                  backgroundColor: layer.enabled ? layer.color : '#374151',
                }}
              />
              <span className="flex-1">{layer.label}</span>
              {layer.enabled ? (
                <Eye className="h-3.5 w-3.5 text-gray-400" />
              ) : (
                <EyeOff className="h-3.5 w-3.5 text-gray-600" />
              )}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
