'use client';

import { useState } from 'react';
import { cn } from '@/lib/utils';
import { StatCard } from '@/components/dashboard/stat-card';
import { BarChart } from '@/components/charts/bar-chart';
import {
  Database,
  HardDrive,
  Clock,
  Search,
  Satellite,
  Radio,
  Waves,
  Cloud,
  AudioLines,
  BarChart3,
  ArrowUpDown,
  CheckCircle,
  Loader2,
  XCircle,
} from 'lucide-react';

/* ── Demo data ───────────────────────────────────────────────── */

const modalities = [
  { key: 'all', label: 'All', icon: Database },
  { key: 'satellite', label: 'Satellite', icon: Satellite },
  { key: 'sensor', label: 'Sensor', icon: Radio },
  { key: 'ocean', label: 'Ocean', icon: Waves },
  { key: 'atmosphere', label: 'Atmosphere', icon: Cloud },
  { key: 'acoustic', label: 'Acoustic', icon: AudioLines },
  { key: 'socioeconomic', label: 'Socioeconomic', icon: BarChart3 },
] as const;

const dataSources = [
  { id: 'DS-001', name: 'Sentinel-2 Multispectral', modality: 'satellite', status: 'active', records: 1_240_000, lastSync: '2 min ago', size: '2.4 TB' },
  { id: 'DS-002', name: 'Landsat-9 Thermal', modality: 'satellite', status: 'active', records: 890_000, lastSync: '15 min ago', size: '1.8 TB' },
  { id: 'DS-003', name: 'IoT Sensor Network (India)', modality: 'sensor', status: 'active', records: 3_400_000, lastSync: '30 sec ago', size: '420 GB' },
  { id: 'DS-004', name: 'Argo Float Array', modality: 'ocean', status: 'active', records: 560_000, lastSync: '1 hr ago', size: '180 GB' },
  { id: 'DS-005', name: 'ERA5 Reanalysis', modality: 'atmosphere', status: 'active', records: 2_100_000, lastSync: '6 hr ago', size: '3.1 TB' },
  { id: 'DS-006', name: 'PAM Acoustic Monitor', modality: 'acoustic', status: 'inactive', records: 320_000, lastSync: '2 days ago', size: '890 GB' },
  { id: 'DS-007', name: 'World Bank Indicators', modality: 'socioeconomic', status: 'active', records: 450_000, lastSync: '1 day ago', size: '12 GB' },
  { id: 'DS-008', name: 'MODIS Fire Detection', modality: 'satellite', status: 'active', records: 780_000, lastSync: '5 min ago', size: '640 GB' },
  { id: 'DS-009', name: 'NOAA Buoy Network', modality: 'ocean', status: 'inactive', records: 210_000, lastSync: '5 days ago', size: '95 GB' },
  { id: 'DS-010', name: 'UN SDG Metrics', modality: 'socioeconomic', status: 'active', records: 180_000, lastSync: '3 days ago', size: '4.2 GB' },
];

const dataRecords = [
  { id: 'REC-100421', source: 'Sentinel-2', modality: 'satellite', tier: 'Gold', date: '2026-02-17', size: '14.2 MB' },
  { id: 'REC-100420', source: 'IoT Sensors', modality: 'sensor', tier: 'Silver', date: '2026-02-17', size: '2.1 KB' },
  { id: 'REC-100419', source: 'ERA5', modality: 'atmosphere', tier: 'Gold', date: '2026-02-17', size: '8.6 MB' },
  { id: 'REC-100418', source: 'Argo Float', modality: 'ocean', tier: 'Silver', date: '2026-02-16', size: '540 KB' },
  { id: 'REC-100417', source: 'PAM Monitor', modality: 'acoustic', tier: 'Bronze', date: '2026-02-16', size: '48.3 MB' },
  { id: 'REC-100416', source: 'World Bank', modality: 'socioeconomic', tier: 'Gold', date: '2026-02-16', size: '1.8 KB' },
  { id: 'REC-100415', source: 'Landsat-9', modality: 'satellite', tier: 'Gold', date: '2026-02-15', size: '22.4 MB' },
  { id: 'REC-100414', source: 'MODIS', modality: 'satellite', tier: 'Silver', date: '2026-02-15', size: '6.7 MB' },
];

const ingestionJobs = [
  { id: 'JOB-301', source: 'Sentinel-2', status: 'running', progress: 72, records: '12,400', started: '14 min ago' },
  { id: 'JOB-300', source: 'IoT Sensors', status: 'completed', progress: 100, records: '84,210', started: '1 hr ago' },
  { id: 'JOB-299', source: 'ERA5 Reanalysis', status: 'completed', progress: 100, records: '45,600', started: '3 hr ago' },
  { id: 'JOB-298', source: 'PAM Acoustic', status: 'failed', progress: 34, records: '2,100', started: '5 hr ago' },
];

const ingestionChart = [
  { day: 'Mon', records: 124000 },
  { day: 'Tue', records: 98000 },
  { day: 'Wed', records: 145000 },
  { day: 'Thu', records: 132000 },
  { day: 'Fri', records: 168000 },
  { day: 'Sat', records: 87000 },
  { day: 'Sun', records: 94000 },
];

const tierColors: Record<string, string> = {
  Gold: 'bg-yellow-500/10 text-yellow-400',
  Silver: 'bg-gray-400/10 text-gray-300',
  Bronze: 'bg-orange-500/10 text-orange-400',
};

/* ── Component ───────────────────────────────────────────────── */

export default function DataPage() {
  const [activeTab, setActiveTab] = useState('all');
  const [search, setSearch] = useState('');

  const filteredSources = dataSources.filter((ds) => {
    const matchesTab = activeTab === 'all' || ds.modality === activeTab;
    const matchesSearch = ds.name.toLowerCase().includes(search.toLowerCase());
    return matchesTab && matchesSearch;
  });

  const filteredRecords = dataRecords.filter(
    (r) => activeTab === 'all' || r.modality === activeTab
  );

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Data Explorer</h1>
        <p className="mt-1 text-sm text-gray-400">
          Browse, search, and monitor the SwachhZero data lake across all modalities
        </p>
      </div>

      {/* Stats row */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard title="Total Records" value="10.1M" icon={<Database className="h-5 w-5" />} color="green" change={4.2} changeLabel="this week" />
        <StatCard title="Storage Used" value="9.7" unit="TB" icon={<HardDrive className="h-5 w-5" />} color="blue" change={2.1} changeLabel="this week" />
        <StatCard title="Data Sources" value={10} icon={<ArrowUpDown className="h-5 w-5" />} color="purple" />
        <StatCard title="Last Ingestion" value="30s" unit="ago" icon={<Clock className="h-5 w-5" />} color="yellow" />
      </div>

      {/* Modality tabs + search */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex flex-wrap gap-1.5">
          {modalities.map((m) => {
            const Icon = m.icon;
            return (
              <button
                key={m.key}
                onClick={() => setActiveTab(m.key)}
                className={cn(
                  'flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition-colors',
                  activeTab === m.key
                    ? 'bg-earth-500 text-white'
                    : 'bg-gray-800 text-gray-400 hover:bg-gray-700 hover:text-gray-200'
                )}
              >
                <Icon className="h-3.5 w-3.5" />
                {m.label}
              </button>
            );
          })}
        </div>
        <div className="relative">
          <Search className="absolute left-3 top-2 h-4 w-4 text-gray-500" />
          <input
            type="text"
            placeholder="Search sources…"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="rounded-lg border border-gray-700 bg-gray-800 py-1.5 pl-9 pr-3 text-sm text-gray-200 placeholder:text-gray-500 focus:border-earth-500 focus:outline-none"
          />
        </div>
      </div>

      {/* Data sources table */}
      <div className="card">
        <h3 className="mb-4 text-sm font-semibold text-gray-300">Data Sources</h3>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-gray-800 text-left text-xs text-gray-500">
                <th className="pb-2 font-medium">Name</th>
                <th className="pb-2 font-medium">Modality</th>
                <th className="pb-2 font-medium">Status</th>
                <th className="pb-2 font-medium">Records</th>
                <th className="pb-2 font-medium">Size</th>
                <th className="pb-2 font-medium">Last Sync</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-800/50">
              {filteredSources.map((ds) => (
                <tr key={ds.id} className="text-gray-300">
                  <td className="py-2.5 font-medium">{ds.name}</td>
                  <td className="py-2.5">
                    <span className="rounded-full bg-gray-800 px-2 py-0.5 text-xs capitalize text-gray-400">
                      {ds.modality}
                    </span>
                  </td>
                  <td className="py-2.5">
                    <span
                      className={cn(
                        'rounded-full px-2 py-0.5 text-xs font-medium',
                        ds.status === 'active'
                          ? 'bg-earth-500/10 text-earth-400'
                          : 'bg-gray-500/10 text-gray-400'
                      )}
                    >
                      {ds.status}
                    </span>
                  </td>
                  <td className="py-2.5 font-mono text-xs">{ds.records.toLocaleString()}</td>
                  <td className="py-2.5 text-gray-400">{ds.size}</td>
                  <td className="py-2.5 text-gray-500">{ds.lastSync}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Records + Ingestion row */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Records table */}
        <div className="card">
          <h3 className="mb-4 text-sm font-semibold text-gray-300">Recent Records</h3>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-gray-800 text-left text-xs text-gray-500">
                  <th className="pb-2 font-medium">ID</th>
                  <th className="pb-2 font-medium">Source</th>
                  <th className="pb-2 font-medium">Modality</th>
                  <th className="pb-2 font-medium">Tier</th>
                  <th className="pb-2 font-medium">Date</th>
                  <th className="pb-2 font-medium">Size</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/50">
                {filteredRecords.map((r) => (
                  <tr key={r.id} className="text-gray-300">
                    <td className="py-2 font-mono text-xs">{r.id}</td>
                    <td className="py-2">{r.source}</td>
                    <td className="py-2 text-gray-400 capitalize">{r.modality}</td>
                    <td className="py-2">
                      <span className={cn('rounded-full px-2 py-0.5 text-xs font-medium', tierColors[r.tier])}>
                        {r.tier}
                      </span>
                    </td>
                    <td className="py-2 text-gray-500">{r.date}</td>
                    <td className="py-2 text-gray-400">{r.size}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Ingestion jobs */}
        <div className="space-y-4">
          <div className="card">
            <h3 className="mb-4 text-sm font-semibold text-gray-300">Ingestion Jobs</h3>
            <div className="space-y-3">
              {ingestionJobs.map((job) => (
                <div key={job.id} className="rounded-lg bg-gray-800/50 px-4 py-3">
                  <div className="mb-1.5 flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      {job.status === 'running' && <Loader2 className="h-3.5 w-3.5 animate-spin text-ocean-400" />}
                      {job.status === 'completed' && <CheckCircle className="h-3.5 w-3.5 text-earth-400" />}
                      {job.status === 'failed' && <XCircle className="h-3.5 w-3.5 text-red-400" />}
                      <span className="text-sm font-medium text-gray-200">{job.source}</span>
                    </div>
                    <span className="font-mono text-xs text-gray-500">{job.id}</span>
                  </div>
                  <div className="mb-1 h-1.5 rounded-full bg-gray-700">
                    <div
                      className={cn(
                        'h-1.5 rounded-full transition-all',
                        job.status === 'failed' ? 'bg-red-500' : job.status === 'running' ? 'bg-ocean-400' : 'bg-earth-500'
                      )}
                      style={{ width: `${job.progress}%` }}
                    />
                  </div>
                  <div className="flex justify-between text-[11px] text-gray-500">
                    <span>{job.records} records</span>
                    <span>{job.started}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Ingestion chart */}
      <BarChart
        data={ingestionChart}
        xKey="day"
        yKey="records"
        color="#0ea5e9"
        title="Weekly Ingestion Volume"
        height={220}
      />
    </div>
  );
}
