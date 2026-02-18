'use client';

import { useState } from 'react';
import { cn } from '@/lib/utils';
import { StatCard } from '@/components/dashboard/stat-card';
import { AreaChart } from '@/components/charts/area-chart';
import {
  Brain,
  Play,
  Clock,
  Target,
  ChevronDown,
  Sparkles,
  Shield,
  BarChart3,
} from 'lucide-react';

/* ── Demo data ───────────────────────────────────────────────── */

const models = [
  { id: 'earth-fm-v2', name: 'Earth Foundation Model v2', accuracy: 94.2 },
  { id: 'climate-pinn', name: 'Climate PINN', accuracy: 91.8 },
  { id: 'eco-gnn', name: 'Ecosystem GNN', accuracy: 89.5 },
  { id: 'air-transformer', name: 'AirQuality Transformer', accuracy: 92.1 },
  { id: 'water-lstm', name: 'WaterQuality LSTM', accuracy: 88.7 },
  { id: 'landuse-unet', name: 'LandUse U-Net', accuracy: 90.3 },
];

const predictionTypes = [
  'climate',
  'biodiversity',
  'air_quality',
  'water_quality',
  'land_use',
  'carbon',
] as const;

const recentPredictions = [
  { id: 'PRD-2041', model: 'Earth Foundation Model v2', type: 'climate', region: 'South Asia', confidence: 0.94, date: '2026-02-17', status: 'completed' },
  { id: 'PRD-2040', model: 'Climate PINN', type: 'carbon', region: 'Amazon Basin', confidence: 0.91, date: '2026-02-17', status: 'completed' },
  { id: 'PRD-2039', model: 'AirQuality Transformer', type: 'air_quality', region: 'Beijing Metro', confidence: 0.87, date: '2026-02-16', status: 'completed' },
  { id: 'PRD-2038', model: 'Ecosystem GNN', type: 'biodiversity', region: 'Coral Triangle', confidence: 0.82, date: '2026-02-16', status: 'running' },
  { id: 'PRD-2037', model: 'WaterQuality LSTM', type: 'water_quality', region: 'Ganges Delta', confidence: 0.89, date: '2026-02-15', status: 'completed' },
  { id: 'PRD-2036', model: 'LandUse U-Net', type: 'land_use', region: 'Sub-Saharan Africa', confidence: 0.85, date: '2026-02-15', status: 'failed' },
];

const demoResults = Array.from({ length: 30 }, (_, i) => ({
  day: `Day ${i + 1}`,
  value: 42 + Math.sin(i / 5) * 12 + Math.random() * 4,
}));

/* ── Component ───────────────────────────────────────────────── */

export default function PredictionsPage() {
  const [selectedModel, setSelectedModel] = useState(models[0].id);
  const [predType, setPredType] = useState<string>(predictionTypes[0]);
  const [bbox, setBbox] = useState({ north: '28.7', south: '28.4', east: '77.3', west: '77.0' });
  const [dateRange, setDateRange] = useState({ start: '2026-02-01', end: '2026-03-01' });
  const [showResults, setShowResults] = useState(false);

  const handleRun = () => setShowResults(true);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold tracking-tight">AI Predictions</h1>
        <p className="mt-1 text-sm text-gray-400">
          Run environmental predictions using SwachhZero&apos;s ML model ensemble
        </p>
      </div>

      {/* KPI row */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard title="Models Available" value={6} icon={<Brain className="h-5 w-5" />} color="purple" />
        <StatCard title="Predictions Today" value={128} icon={<Sparkles className="h-5 w-5" />} color="blue" change={12.4} changeLabel="vs yesterday" />
        <StatCard title="Avg Confidence" value="91.2" unit="%" icon={<Target className="h-5 w-5" />} color="green" />
        <StatCard title="Avg Latency" value="2.4" unit="s" icon={<Clock className="h-5 w-5" />} color="yellow" change={-8.1} changeLabel="vs last week" />
      </div>

      {/* Main grid: form + results */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Input form */}
        <div className="card space-y-5 lg:col-span-1">
          <h3 className="text-sm font-semibold text-gray-300">Configure Prediction</h3>

          {/* Model selection */}
          <div>
            <label className="mb-1.5 block text-xs font-medium text-gray-400">Model</label>
            <div className="relative">
              <select
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                className="w-full appearance-none rounded-lg border border-gray-700 bg-gray-800 px-3 py-2 text-sm text-gray-200 focus:border-earth-500 focus:outline-none focus:ring-1 focus:ring-earth-500"
              >
                {models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name} ({m.accuracy}%)
                  </option>
                ))}
              </select>
              <ChevronDown className="pointer-events-none absolute right-3 top-2.5 h-4 w-4 text-gray-500" />
            </div>
          </div>

          {/* Prediction type */}
          <div>
            <label className="mb-1.5 block text-xs font-medium text-gray-400">Prediction Type</label>
            <div className="flex flex-wrap gap-2">
              {predictionTypes.map((t) => (
                <button
                  key={t}
                  onClick={() => setPredType(t)}
                  className={cn(
                    'rounded-full px-3 py-1 text-xs font-medium transition-colors',
                    predType === t
                      ? 'bg-earth-500 text-white'
                      : 'bg-gray-800 text-gray-400 hover:bg-gray-700 hover:text-gray-200'
                  )}
                >
                  {t.replace('_', ' ')}
                </button>
              ))}
            </div>
          </div>

          {/* Bounding box */}
          <div>
            <label className="mb-1.5 block text-xs font-medium text-gray-400">Bounding Box</label>
            <div className="grid grid-cols-2 gap-2">
              {(['north', 'south', 'east', 'west'] as const).map((dir) => (
                <div key={dir}>
                  <span className="text-[10px] uppercase text-gray-500">{dir}</span>
                  <input
                    type="number"
                    step="0.1"
                    value={bbox[dir]}
                    onChange={(e) => setBbox({ ...bbox, [dir]: e.target.value })}
                    className="w-full rounded-lg border border-gray-700 bg-gray-800 px-2.5 py-1.5 text-sm text-gray-200 focus:border-earth-500 focus:outline-none"
                  />
                </div>
              ))}
            </div>
          </div>

          {/* Date range */}
          <div>
            <label className="mb-1.5 block text-xs font-medium text-gray-400">Date Range</label>
            <div className="grid grid-cols-2 gap-2">
              <input
                type="date"
                value={dateRange.start}
                onChange={(e) => setDateRange({ ...dateRange, start: e.target.value })}
                className="rounded-lg border border-gray-700 bg-gray-800 px-2.5 py-1.5 text-sm text-gray-200 focus:border-earth-500 focus:outline-none"
              />
              <input
                type="date"
                value={dateRange.end}
                onChange={(e) => setDateRange({ ...dateRange, end: e.target.value })}
                className="rounded-lg border border-gray-700 bg-gray-800 px-2.5 py-1.5 text-sm text-gray-200 focus:border-earth-500 focus:outline-none"
              />
            </div>
          </div>

          {/* Run button */}
          <button
            onClick={handleRun}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-earth-500 px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-earth-600"
          >
            <Play className="h-4 w-4" />
            Run Prediction
          </button>
        </div>

        {/* Results area */}
        <div className="space-y-6 lg:col-span-2">
          {showResults ? (
            <>
              {/* Confidence & interpretability */}
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                <div className="card flex flex-col items-center justify-center py-5">
                  <Shield className="mb-2 h-8 w-8 text-earth-400" />
                  <span className="text-2xl font-bold">94.2%</span>
                  <span className="text-xs text-gray-400">Confidence Score</span>
                </div>
                <div className="card flex flex-col items-center justify-center py-5">
                  <BarChart3 className="mb-2 h-8 w-8 text-ocean-400" />
                  <span className="text-2xl font-bold">0.87</span>
                  <span className="text-xs text-gray-400">R² Score</span>
                </div>
                <div className="card flex flex-col items-center justify-center py-5">
                  <Sparkles className="mb-2 h-8 w-8 text-purple-400" />
                  <span className="text-2xl font-bold">High</span>
                  <span className="text-xs text-gray-400">Interpretability</span>
                </div>
              </div>

              {/* Prediction chart */}
              <AreaChart
                data={demoResults}
                xKey="day"
                yKey="value"
                color="#22c55e"
                title={`${predType.replace('_', ' ')} Prediction — 30-Day Forecast`}
                height={260}
              />

              {/* Top features */}
              <div className="card">
                <h3 className="mb-3 text-sm font-semibold text-gray-300">Top Contributing Features</h3>
                <div className="space-y-2">
                  {[
                    { feature: 'NDVI Vegetation Index', importance: 0.34 },
                    { feature: 'Sea Surface Temperature', importance: 0.22 },
                    { feature: 'Wind Speed (10m)', importance: 0.18 },
                    { feature: 'Soil Moisture', importance: 0.14 },
                    { feature: 'Historical Trend', importance: 0.12 },
                  ].map((f) => (
                    <div key={f.feature} className="flex items-center gap-3">
                      <span className="w-40 shrink-0 text-xs text-gray-400">{f.feature}</span>
                      <div className="flex-1">
                        <div className="h-2 rounded-full bg-gray-800">
                          <div
                            className="h-2 rounded-full bg-earth-500"
                            style={{ width: `${f.importance * 100}%` }}
                          />
                        </div>
                      </div>
                      <span className="w-10 text-right font-mono text-xs text-gray-300">
                        {(f.importance * 100).toFixed(0)}%
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </>
          ) : (
            <div className="card flex h-80 flex-col items-center justify-center text-center">
              <Brain className="mb-4 h-12 w-12 text-gray-600" />
              <p className="text-sm text-gray-400">
                Configure parameters and click <strong>Run Prediction</strong> to see results
              </p>
            </div>
          )}
        </div>
      </div>

      {/* Recent predictions table */}
      <div className="card">
        <h3 className="mb-4 text-sm font-semibold text-gray-300">Recent Predictions</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-gray-800 text-left text-xs text-gray-500">
                <th className="pb-2 font-medium">ID</th>
                <th className="pb-2 font-medium">Model</th>
                <th className="pb-2 font-medium">Type</th>
                <th className="pb-2 font-medium">Region</th>
                <th className="pb-2 font-medium">Confidence</th>
                <th className="pb-2 font-medium">Date</th>
                <th className="pb-2 font-medium">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-800/50">
              {recentPredictions.map((p) => (
                <tr key={p.id} className="text-gray-300">
                  <td className="py-2.5 font-mono text-xs">{p.id}</td>
                  <td className="py-2.5">{p.model}</td>
                  <td className="py-2.5">
                    <span className="rounded-full bg-gray-800 px-2 py-0.5 text-xs text-gray-300">
                      {p.type.replace('_', ' ')}
                    </span>
                  </td>
                  <td className="py-2.5 text-gray-400">{p.region}</td>
                  <td className="py-2.5 font-mono">{(p.confidence * 100).toFixed(0)}%</td>
                  <td className="py-2.5 text-gray-400">{p.date}</td>
                  <td className="py-2.5">
                    <span
                      className={cn(
                        'rounded-full px-2 py-0.5 text-xs font-medium',
                        p.status === 'completed'
                          ? 'bg-earth-500/10 text-earth-400'
                          : p.status === 'running'
                            ? 'bg-ocean-500/10 text-ocean-400'
                            : 'bg-red-500/10 text-red-400'
                      )}
                    >
                      {p.status}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
