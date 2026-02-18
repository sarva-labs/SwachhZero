'use client';

import { EarthMetrics } from '@/components/dashboard/earth-metrics';
import { AreaChart } from '@/components/charts/area-chart';
import { EarthMap } from '@/components/map/earth-map';
import { Activity, Satellite, CheckCircle, AlertTriangle } from 'lucide-react';

/** Demo time-series sensor data */
const sensorData = Array.from({ length: 24 }, (_, i) => ({
  time: `${String(i).padStart(2, '0')}:00`,
  temperature: 22 + Math.sin(i / 4) * 3 + Math.random() * 0.5,
  humidity: 55 + Math.cos(i / 6) * 15 + Math.random() * 2,
  aqi: 40 + Math.sin(i / 3) * 20 + Math.random() * 5,
}));

/** Demo recent predictions */
const recentPredictions = [
  { id: 'pred-001', type: 'Deforestation', region: 'Amazon Basin', confidence: 0.92, date: '2026-02-17', status: 'completed' },
  { id: 'pred-002', type: 'Air Quality', region: 'Delhi NCR', confidence: 0.87, date: '2026-02-17', status: 'completed' },
  { id: 'pred-003', type: 'Flood Risk', region: 'Bangladesh Delta', confidence: 0.78, date: '2026-02-16', status: 'completed' },
  { id: 'pred-004', type: 'Temperature', region: 'Arctic Circle', confidence: 0.94, date: '2026-02-16', status: 'running' },
  { id: 'pred-005', type: 'Biodiversity', region: 'Great Barrier Reef', confidence: 0.81, date: '2026-02-15', status: 'completed' },
];

export default function DashboardPage() {
  return (
    <div className="space-y-6">
      {/* Page title */}
      <div>
        <h1 className="text-2xl font-bold tracking-tight">
          Planetary Intelligence Dashboard
        </h1>
        <p className="mt-1 text-sm text-gray-400">
          Real-time monitoring of Earth&apos;s vital signs
        </p>
      </div>

      {/* KPI Metrics */}
      <EarthMetrics />

      {/* Main content grid */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Sensor chart - spans 2 cols */}
        <div className="lg:col-span-2">
          <AreaChart
            data={sensorData}
            xKey="time"
            yKey="aqi"
            color="#0ea5e9"
            title="Real-time Air Quality Index (24h)"
            height={280}
          />
        </div>

        {/* System status */}
        <div className="card">
          <h3 className="mb-4 text-sm font-semibold text-gray-300">
            System Status
          </h3>
          <div className="space-y-3">
            {[
              { label: 'API Gateway', status: 'healthy', icon: Activity },
              { label: 'Satellite Feed', status: 'healthy', icon: Satellite },
              { label: 'ML Pipeline', status: 'healthy', icon: CheckCircle },
              { label: 'Sensor Network', status: 'warning', icon: AlertTriangle },
            ].map((item) => {
              const Icon = item.icon;
              const isHealthy = item.status === 'healthy';
              return (
                <div
                  key={item.label}
                  className="flex items-center justify-between rounded-lg bg-gray-800/50 px-3 py-2"
                >
                  <div className="flex items-center gap-2">
                    <Icon
                      className={`h-4 w-4 ${isHealthy ? 'text-earth-400' : 'text-yellow-400'}`}
                    />
                    <span className="text-sm text-gray-300">{item.label}</span>
                  </div>
                  <span
                    className={`rounded-full px-2 py-0.5 text-xs font-medium ${
                      isHealthy
                        ? 'bg-earth-500/10 text-earth-400'
                        : 'bg-yellow-500/10 text-yellow-400'
                    }`}
                  >
                    {item.status}
                  </span>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Map + Predictions */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* World map */}
        <div>
          <h3 className="mb-3 text-sm font-semibold text-gray-300">
            Global Sensor Network
          </h3>
          <EarthMap height="320px" />
        </div>

        {/* Recent predictions table */}
        <div className="card">
          <h3 className="mb-4 text-sm font-semibold text-gray-300">
            Recent Predictions
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-gray-800 text-left text-xs text-gray-500">
                  <th className="pb-2 font-medium">Type</th>
                  <th className="pb-2 font-medium">Region</th>
                  <th className="pb-2 font-medium">Confidence</th>
                  <th className="pb-2 font-medium">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/50">
                {recentPredictions.map((pred) => (
                  <tr key={pred.id} className="text-gray-300">
                    <td className="py-2.5 font-medium">{pred.type}</td>
                    <td className="py-2.5 text-gray-400">{pred.region}</td>
                    <td className="py-2.5">
                      <span className="font-mono">
                        {(pred.confidence * 100).toFixed(0)}%
                      </span>
                    </td>
                    <td className="py-2.5">
                      <span
                        className={`rounded-full px-2 py-0.5 text-xs font-medium ${
                          pred.status === 'completed'
                            ? 'bg-earth-500/10 text-earth-400'
                            : 'bg-ocean-500/10 text-ocean-400'
                        }`}
                      >
                        {pred.status}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
