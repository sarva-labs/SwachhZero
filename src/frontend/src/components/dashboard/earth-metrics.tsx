'use client';

import {
  Thermometer,
  Wind,
  Leaf,
  TreePine,
  Waves,
  Cloud,
} from 'lucide-react';
import { StatCard } from './stat-card';

const metrics = [
  {
    title: 'Global Temperature Anomaly',
    value: '+1.45',
    unit: '°C',
    change: 2.1,
    changeLabel: 'vs last year',
    icon: <Thermometer className="h-5 w-5" />,
    color: 'red' as const,
  },
  {
    title: 'CO₂ Level',
    value: '421.3',
    unit: 'ppm',
    change: 0.6,
    changeLabel: 'vs last year',
    icon: <Cloud className="h-5 w-5" />,
    color: 'yellow' as const,
  },
  {
    title: 'Air Quality Index',
    value: '62',
    unit: 'AQI',
    change: -3.2,
    changeLabel: 'vs last month',
    icon: <Wind className="h-5 w-5" />,
    color: 'green' as const,
  },
  {
    title: 'Biodiversity Index',
    value: '0.73',
    unit: 'BII',
    change: -1.4,
    changeLabel: 'vs last year',
    icon: <Leaf className="h-5 w-5" />,
    color: 'purple' as const,
  },
  {
    title: 'Forest Coverage',
    value: '31.2',
    unit: '%',
    change: -0.8,
    changeLabel: 'vs 2020',
    icon: <TreePine className="h-5 w-5" />,
    color: 'green' as const,
  },
  {
    title: 'Ocean pH',
    value: '8.07',
    unit: 'pH',
    change: -0.3,
    changeLabel: 'vs pre-industrial',
    icon: <Waves className="h-5 w-5" />,
    color: 'blue' as const,
  },
];

export function EarthMetrics() {
  return (
    <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
      {metrics.map((metric) => (
        <StatCard key={metric.title} {...metric} />
      ))}
    </div>
  );
}
