'use client';

import { useEffect, useRef, useState } from 'react';
import { useAppStore } from '@/lib/store';

const MAP_STYLE =
  process.env.NEXT_PUBLIC_MAP_STYLE ||
  'https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json';

/** Demo sensor locations for map markers */
const DEMO_SENSORS = [
  { lng: -73.935, lat: 40.73, label: 'NYC Air Quality', aqi: 45 },
  { lng: -0.118, lat: 51.509, label: 'London Sensor', aqi: 38 },
  { lng: 72.877, lat: 19.076, label: 'Mumbai Monitor', aqi: 152 },
  { lng: 116.397, lat: 39.904, label: 'Beijing Station', aqi: 89 },
  { lng: 139.691, lat: 35.689, label: 'Tokyo Sensor', aqi: 31 },
  { lng: -46.633, lat: -23.55, label: 'São Paulo Node', aqi: 67 },
  { lng: 28.979, lat: 41.008, label: 'Istanbul Monitor', aqi: 72 },
  { lng: 37.618, lat: 55.751, label: 'Moscow Station', aqi: 58 },
];

interface EarthMapProps {
  height?: string;
  showMarkers?: boolean;
  interactive?: boolean;
}

export function EarthMap({
  height = '100%',
  showMarkers = true,
  interactive = true,
}: EarthMapProps) {
  const mapContainer = useRef<HTMLDivElement>(null);
  const mapRef = useRef<unknown>(null);
  const [mapLoaded, setMapLoaded] = useState(false);
  const [selectedSensor, setSelectedSensor] = useState<(typeof DEMO_SENSORS)[0] | null>(null);
  const { mapCenter, mapZoom } = useAppStore();

  useEffect(() => {
    if (!mapContainer.current || mapRef.current) return;

    let isMounted = true;

    async function initMap() {
      try {
        const maplibregl = await import('maplibre-gl');
        await import('maplibre-gl/dist/maplibre-gl.css');

        if (!isMounted || !mapContainer.current) return;

        const map = new maplibregl.default.Map({
          container: mapContainer.current,
          style: MAP_STYLE,
          center: [mapCenter[0], mapCenter[1]],
          zoom: mapZoom,
          attributionControl: false,
          interactive,
        });

        map.addControl(
          new maplibregl.default.NavigationControl({ showCompass: true }),
          'top-right'
        );

        map.on('load', () => {
          if (!isMounted) return;
          setMapLoaded(true);

          if (showMarkers) {
            DEMO_SENSORS.forEach((sensor) => {
              const color =
                sensor.aqi < 50
                  ? '#22c55e'
                  : sensor.aqi < 100
                    ? '#eab308'
                    : '#ef4444';

              const el = document.createElement('div');
              el.className = 'sensor-marker';
              el.style.width = '14px';
              el.style.height = '14px';
              el.style.borderRadius = '50%';
              el.style.backgroundColor = color;
              el.style.border = '2px solid rgba(255,255,255,0.3)';
              el.style.cursor = 'pointer';
              el.style.boxShadow = `0 0 8px ${color}40`;

              el.addEventListener('click', () => {
                setSelectedSensor(sensor);
              });

              new maplibregl.default.Marker({ element: el })
                .setLngLat([sensor.lng, sensor.lat])
                .addTo(map);
            });
          }
        });

        mapRef.current = map;
      } catch {
        console.warn('MapLibre GL failed to initialize — map requires browser environment');
      }
    }

    initMap();

    return () => {
      isMounted = false;
    };
  }, [mapCenter, mapZoom, showMarkers, interactive]);

  return (
    <div className="relative overflow-hidden rounded-xl border border-gray-800" style={{ height }}>
      <div ref={mapContainer} className="h-full w-full" />

      {!mapLoaded && (
        <div className="absolute inset-0 flex items-center justify-center bg-gray-900">
          <div className="text-center">
            <div className="mx-auto mb-3 h-8 w-8 animate-spin rounded-full border-2 border-earth-500 border-t-transparent" />
            <p className="text-sm text-gray-400">Loading map...</p>
          </div>
        </div>
      )}

      {selectedSensor && (
        <div className="absolute bottom-4 left-4 z-10 w-64 rounded-xl border border-gray-700 bg-gray-900/95 p-4 backdrop-blur-sm">
          <div className="flex items-start justify-between">
            <h4 className="text-sm font-semibold text-gray-200">{selectedSensor.label}</h4>
            <button
              onClick={() => setSelectedSensor(null)}
              className="text-gray-500 hover:text-gray-300"
            >
              ✕
            </button>
          </div>
          <div className="mt-2 space-y-1">
            <p className="text-xs text-gray-400">
              AQI: <span className="font-mono font-bold text-gray-200">{selectedSensor.aqi}</span>
            </p>
            <p className="text-xs text-gray-400">
              Coords: {selectedSensor.lat.toFixed(3)}, {selectedSensor.lng.toFixed(3)}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
