'use client';

import { useState, useMemo } from 'react';
import { cn } from '@/lib/utils';
import { LineChart } from '@/components/charts/line-chart';
import { StatCard } from '@/components/dashboard/stat-card';
import {
  Leaf,
  Factory,
  Zap,
  Timer,
  Play,
  Layers,
  Thermometer,
  Waves,
} from 'lucide-react';

/* ── Templates ───────────────────────────────────────────────── */

const templates = [
  { id: 'net-zero', name: 'Net Zero 2050', icon: Leaf, desc: 'Aggressive decarbonization reaching net zero emissions by 2050.', color: 'text-earth-400' },
  { id: 'bau', name: 'Business as Usual', icon: Factory, desc: 'Current policies with no additional climate action.', color: 'text-yellow-400' },
  { id: 'rapid', name: 'Rapid Transition', icon: Zap, desc: 'Accelerated clean energy adoption and systemic change.', color: 'text-ocean-400' },
  { id: 'delayed', name: 'Delayed Action', icon: Timer, desc: 'Major policies delayed until 2035; catch-up period follows.', color: 'text-red-400' },
];

interface ParamDef {
  key: string;
  label: string;
  min: number;
  max: number;
  step: number;
  unit: string;
  defaults: Record<string, number>;
}

const paramDefs: ParamDef[] = [
  { key: 'carbon_tax_rate', label: 'Carbon Tax Rate', min: 0, max: 200, step: 5, unit: '$/tCO₂', defaults: { 'net-zero': 120, bau: 15, rapid: 180, delayed: 40 } },
  { key: 'renewable_investment', label: 'Renewable Investment', min: 0, max: 100, step: 5, unit: '% GDP', defaults: { 'net-zero': 3.5, bau: 0.8, rapid: 5.0, delayed: 1.5 } },
  { key: 'reforestation_rate', label: 'Reforestation Rate', min: 0, max: 50, step: 1, unit: 'Mha/yr', defaults: { 'net-zero': 25, bau: 5, rapid: 40, delayed: 10 } },
  { key: 'efficiency_policy', label: 'Efficiency Policy', min: 0, max: 100, step: 5, unit: '% improvement', defaults: { 'net-zero': 60, bau: 15, rapid: 80, delayed: 30 } },
  { key: 'adaptation_budget', label: 'Adaptation Budget', min: 0, max: 500, step: 10, unit: '$B/yr', defaults: { 'net-zero': 250, bau: 50, rapid: 400, delayed: 100 } },
];

/* ── Projection generation ───────────────────────────────────── */

function generateProjection(templateId: string, params: Record<string, number>) {
  const years: Record<string, unknown>[] = [];
  const taxFactor = params.carbon_tax_rate / 200;
  const renewFactor = params.renewable_investment / 5;
  const reforestFactor = params.reforestation_rate / 40;

  for (let y = 2025; y <= 2100; y += 5) {
    const t = (y - 2025) / 75;
    const base = templateId === 'bau' ? 1.4 : templateId === 'delayed' ? 1.1 : 0.6;
    years.push({
      year: y,
      temperature: +(1.1 + base * t * (1 - taxFactor * 0.3) + Math.random() * 0.05).toFixed(2),
      co2: +(420 + (templateId === 'bau' ? 180 : templateId === 'delayed' ? 120 : -80 * renewFactor) * t + Math.random() * 2).toFixed(0),
      seaLevel: +(0.2 + (0.3 + base * 0.5) * t * (1 - reforestFactor * 0.15) + Math.random() * 0.01).toFixed(2),
      gdpImpact: +(-base * 4 * t * (1 - taxFactor * 0.2) + Math.random() * 0.2).toFixed(2),
    });
  }
  return years;
}

/* ── Component ───────────────────────────────────────────────── */

export default function ScenariosPage() {
  const [activeTemplate, setActiveTemplate] = useState('net-zero');
  const [params, setParams] = useState<Record<string, number>>(() => {
    const init: Record<string, number> = {};
    paramDefs.forEach((p) => { init[p.key] = p.defaults['net-zero']; });
    return init;
  });
  const [comparisons, setComparisons] = useState<string[]>([]);

  const handleSelectTemplate = (id: string) => {
    setActiveTemplate(id);
    const newParams: Record<string, number> = {};
    paramDefs.forEach((p) => { newParams[p.key] = p.defaults[id]; });
    setParams(newParams);
  };

  const toggleComparison = (id: string) => {
    setComparisons((prev) =>
      prev.includes(id) ? prev.filter((c) => c !== id) : [...prev, id]
    );
  };

  /* Merge main + comparison data */
  const projectionData = useMemo(() => {
    const main = generateProjection(activeTemplate, params);
    if (comparisons.length === 0) return main;

    const compData = comparisons.map((cId) => {
      const cParams: Record<string, number> = {};
      paramDefs.forEach((p) => { cParams[p.key] = p.defaults[cId]; });
      return { id: cId, data: generateProjection(cId, cParams) };
    });

    return main.map((row, i) => {
      const merged: Record<string, unknown> = { ...row };
      compData.forEach((c) => {
        merged[`temperature_${c.id}`] = c.data[i].temperature;
        merged[`co2_${c.id}`] = c.data[i].co2;
        merged[`seaLevel_${c.id}`] = c.data[i].seaLevel;
        merged[`gdpImpact_${c.id}`] = c.data[i].gdpImpact;
      });
      return merged;
    });
  }, [activeTemplate, params, comparisons]);

  /* Build chart series */
  const buildSeries = (mainKey: string, mainLabel: string, mainColor: string) => {
    const colorMap: Record<string, string> = {
      'net-zero': '#22c55e',
      bau: '#eab308',
      rapid: '#0ea5e9',
      delayed: '#ef4444',
    };
    const series = [{ key: mainKey, label: `${mainLabel} (${templates.find((t) => t.id === activeTemplate)?.name})`, color: mainColor }];
    comparisons.forEach((cId) => {
      const t = templates.find((tpl) => tpl.id === cId);
      series.push({ key: `${mainKey}_${cId}`, label: `${mainLabel} (${t?.name})`, color: colorMap[cId] || '#9ca3af' });
    });
    return series;
  };

  const lastRow = projectionData[projectionData.length - 1] as Record<string, number>;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Scenario Simulator</h1>
        <p className="mt-1 text-sm text-gray-400">
          Model future climate trajectories under different policy scenarios (2025–2100)
        </p>
      </div>

      {/* Template cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {templates.map((t) => {
          const Icon = t.icon;
          const isActive = activeTemplate === t.id;
          const isCompared = comparisons.includes(t.id);
          return (
            <div
              key={t.id}
              onClick={() => handleSelectTemplate(t.id)}
              className={cn(
                'card cursor-pointer transition-all',
                isActive ? 'border-earth-500 ring-1 ring-earth-500/30' : 'hover:border-gray-600'
              )}
            >
              <div className="flex items-start justify-between">
                <Icon className={cn('h-6 w-6', t.color)} />
                {!isActive && (
                  <button
                    onClick={(e) => { e.stopPropagation(); toggleComparison(t.id); }}
                    className={cn(
                      'rounded px-2 py-0.5 text-[10px] font-medium transition-colors',
                      isCompared
                        ? 'bg-ocean-500/20 text-ocean-400'
                        : 'bg-gray-800 text-gray-500 hover:text-gray-300'
                    )}
                  >
                    {isCompared ? 'Compared' : 'Compare'}
                  </button>
                )}
              </div>
              <h3 className="mt-3 text-sm font-semibold text-gray-200">{t.name}</h3>
              <p className="mt-1 text-xs text-gray-500">{t.desc}</p>
            </div>
          );
        })}
      </div>

      {/* Parameters + KPIs row */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        {/* Sliders */}
        <div className="card space-y-4 lg:col-span-1">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-gray-300">Parameters</h3>
            <Layers className="h-4 w-4 text-gray-500" />
          </div>
          {paramDefs.map((p) => (
            <div key={p.key}>
              <div className="mb-1 flex items-center justify-between">
                <span className="text-xs text-gray-400">{p.label}</span>
                <span className="font-mono text-xs text-gray-300">
                  {params[p.key]} <span className="text-gray-500">{p.unit}</span>
                </span>
              </div>
              <input
                type="range"
                min={p.min}
                max={p.max}
                step={p.step}
                value={params[p.key]}
                onChange={(e) => setParams({ ...params, [p.key]: Number(e.target.value) })}
                className="w-full accent-earth-500"
              />
            </div>
          ))}
        </div>

        {/* KPI outcomes */}
        <div className="grid grid-cols-2 gap-4 lg:col-span-2">
          <StatCard title="Temperature (2100)" value={lastRow?.temperature ?? '—'} unit="°C" icon={<Thermometer className="h-5 w-5" />} color="red" />
          <StatCard title="CO₂ (2100)" value={lastRow?.co2 ?? '—'} unit="ppm" icon={<Factory className="h-5 w-5" />} color="yellow" />
          <StatCard title="Sea Level Rise" value={lastRow?.seaLevel ?? '—'} unit="m" icon={<Waves className="h-5 w-5" />} color="blue" />
          <StatCard title="GDP Impact" value={lastRow?.gdpImpact ?? '—'} unit="%" icon={<Play className="h-5 w-5" />} color="purple" />
        </div>
      </div>

      {/* Projection charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <LineChart
          data={projectionData}
          xKey="year"
          series={buildSeries('temperature', 'Temp', '#ef4444')}
          title="Global Temperature Anomaly (°C)"
          height={260}
        />
        <LineChart
          data={projectionData}
          xKey="year"
          series={buildSeries('co2', 'CO₂', '#eab308')}
          title="Atmospheric CO₂ (ppm)"
          height={260}
        />
        <LineChart
          data={projectionData}
          xKey="year"
          series={buildSeries('seaLevel', 'Sea Level', '#0ea5e9')}
          title="Sea Level Rise (m)"
          height={260}
        />
        <LineChart
          data={projectionData}
          xKey="year"
          series={buildSeries('gdpImpact', 'GDP', '#a855f7')}
          title="GDP Impact (%)"
          height={260}
        />
      </div>
    </div>
  );
}
