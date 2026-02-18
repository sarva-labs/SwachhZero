'use client';

import { EarthMap } from '@/components/map/earth-map';
import { LayerControl } from '@/components/map/layer-control';
import { TimeSlider } from '@/components/map/time-slider';

export default function MapPage() {
  const now = new Date();
  const thirtyDaysAgo = new Date(now.getTime() - 30 * 24 * 60 * 60 * 1000);

  return (
    <div className="flex h-[calc(100vh-7rem)] flex-col gap-4">
      {/* Title bar */}
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Interactive Map</h1>
          <p className="mt-1 text-sm text-gray-400">
            Explore global environmental data layers
          </p>
        </div>
      </div>

      {/* Map + controls */}
      <div className="relative flex-1">
        <EarthMap height="100%" showMarkers interactive />

        {/* Layer control panel */}
        <div className="absolute right-4 top-4 z-10 w-56">
          <LayerControl />
        </div>

        {/* Legend */}
        <div className="absolute left-4 top-4 z-10 rounded-xl border border-gray-700 bg-gray-900/95 p-3 backdrop-blur-sm">
          <h4 className="mb-2 text-xs font-semibold text-gray-400">AQI Legend</h4>
          <div className="space-y-1.5">
            {[
              { color: '#22c55e', label: 'Good (0-50)' },
              { color: '#eab308', label: 'Moderate (51-100)' },
              { color: '#ef4444', label: 'Unhealthy (101+)' },
            ].map((item) => (
              <div key={item.label} className="flex items-center gap-2">
                <div
                  className="h-2.5 w-2.5 rounded-full"
                  style={{ backgroundColor: item.color }}
                />
                <span className="text-xs text-gray-400">{item.label}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Time slider */}
      <TimeSlider startDate={thirtyDaysAgo} endDate={now} />
    </div>
  );
}
