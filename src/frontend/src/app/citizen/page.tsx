'use client';

import { useState } from 'react';
import { cn } from '@/lib/utils';
import { StatCard } from '@/components/dashboard/stat-card';
import {
  Users,
  Eye,
  Trophy,
  Megaphone,
  MapPin,
  Camera,
  Send,
  ChevronDown,
  Star,
  Calendar,
  Target,
} from 'lucide-react';

/* ── Demo data ───────────────────────────────────────────────── */

const observationTypes = [
  'Wildlife Sighting',
  'Pollution Report',
  'Water Quality',
  'Tree Health',
  'Illegal Dumping',
  'Noise Pollution',
  'Flooding',
  'Other',
];

const communityObservations = [
  { id: 'OBS-501', user: 'priya_eco', type: 'Wildlife Sighting', desc: 'Spotted Indian Pangolin near reserve boundary', lat: 19.076, lng: 72.877, date: '2026-02-17', verified: true, upvotes: 24 },
  { id: 'OBS-500', user: 'green_mumbai', type: 'Pollution Report', desc: 'Industrial runoff detected in Mithi River', lat: 19.052, lng: 72.889, date: '2026-02-17', verified: true, upvotes: 48 },
  { id: 'OBS-499', user: 'river_watch', type: 'Water Quality', desc: 'pH levels elevated at sampling point B-14', lat: 28.613, lng: 77.209, date: '2026-02-16', verified: false, upvotes: 12 },
  { id: 'OBS-498', user: 'tree_guardian', type: 'Tree Health', desc: 'Fungal infection on Neem trees in urban park', lat: 12.971, lng: 77.594, date: '2026-02-16', verified: true, upvotes: 18 },
  { id: 'OBS-497', user: 'clean_delhi', type: 'Illegal Dumping', desc: 'Construction waste dumped near wetland area', lat: 28.704, lng: 77.102, date: '2026-02-15', verified: true, upvotes: 67 },
  { id: 'OBS-496', user: 'eco_warrior22', type: 'Noise Pollution', desc: 'Construction noise exceeding 85dB in residential zone', lat: 13.082, lng: 80.270, date: '2026-02-15', verified: false, upvotes: 8 },
];

const leaderboard = [
  { rank: 1, username: 'eco_warrior22', observations: 342, score: 8750, badge: '🏆 Champion' },
  { rank: 2, username: 'green_mumbai', observations: 289, score: 7420, badge: '🥈 Guardian' },
  { rank: 3, username: 'river_watch', observations: 256, score: 6890, badge: '🥉 Protector' },
  { rank: 4, username: 'priya_eco', observations: 198, score: 5340, badge: '⭐ Explorer' },
  { rank: 5, username: 'tree_guardian', observations: 187, score: 4980, badge: '⭐ Explorer' },
  { rank: 6, username: 'clean_delhi', observations: 164, score: 4210, badge: '🌱 Seedling' },
  { rank: 7, username: 'nature_lens', observations: 142, score: 3640, badge: '🌱 Seedling' },
  { rank: 8, username: 'ocean_friend', observations: 128, score: 3190, badge: '🌱 Seedling' },
];

const campaigns = [
  { id: 'CMP-01', title: 'Mumbai Mangrove Watch', desc: 'Document and monitor mangrove health along Mumbai coastline', region: 'Mumbai, MH', start: '2026-01-15', end: '2026-04-15', participants: 234, observations: 1_840, goal: 3000 },
  { id: 'CMP-02', title: 'Yamuna River Clean-Up Audit', desc: 'Track pollution sources and cleanup progress along the Yamuna', region: 'Delhi NCR', start: '2026-02-01', end: '2026-05-01', participants: 156, observations: 920, goal: 2000 },
  { id: 'CMP-03', title: 'Western Ghats Biodiversity Census', desc: 'Citizen-led species documentation in Western Ghats biodiversity hotspot', region: 'Kerala / Karnataka', start: '2026-01-01', end: '2026-06-30', participants: 412, observations: 3_210, goal: 5000 },
  { id: 'CMP-04', title: 'Urban Heat Island Mapping', desc: 'Measure and report temperature variations across major Indian cities', region: 'Pan-India', start: '2026-03-01', end: '2026-08-31', participants: 89, observations: 320, goal: 4000 },
];

/* ── Component ───────────────────────────────────────────────── */

export default function CitizenPage() {
  const [obsType, setObsType] = useState(observationTypes[0]);
  const [obsDesc, setObsDesc] = useState('');
  const [obsLat, setObsLat] = useState('');
  const [obsLng, setObsLng] = useState('');

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    alert(`Observation submitted!\nType: ${obsType}\nDescription: ${obsDesc}\nLocation: ${obsLat}, ${obsLng}`);
    setObsDesc('');
    setObsLat('');
    setObsLng('');
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold tracking-tight">Citizen Science Portal</h1>
        <p className="mt-1 text-sm text-gray-400">
          Contribute environmental observations, join campaigns, and earn recognition
        </p>
      </div>

      {/* Stats row */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard title="Active Citizens" value="1,247" icon={<Users className="h-5 w-5" />} color="green" change={8.3} changeLabel="this month" />
        <StatCard title="Total Observations" value="24.6K" icon={<Eye className="h-5 w-5" />} color="blue" change={12.7} changeLabel="this month" />
        <StatCard title="Active Campaigns" value={4} icon={<Megaphone className="h-5 w-5" />} color="purple" />
        <StatCard title="Verified Reports" value="18.2K" icon={<Trophy className="h-5 w-5" />} color="yellow" />
      </div>

      {/* Submission form + observation map */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Submission form */}
        <div className="card">
          <h3 className="mb-4 text-sm font-semibold text-gray-300">Submit Observation</h3>
          <form onSubmit={handleSubmit} className="space-y-4">
            {/* Type selector */}
            <div>
              <label className="mb-1.5 block text-xs font-medium text-gray-400">Observation Type</label>
              <div className="relative">
                <select
                  value={obsType}
                  onChange={(e) => setObsType(e.target.value)}
                  className="w-full appearance-none rounded-lg border border-gray-700 bg-gray-800 px-3 py-2 text-sm text-gray-200 focus:border-earth-500 focus:outline-none focus:ring-1 focus:ring-earth-500"
                >
                  {observationTypes.map((t) => (
                    <option key={t} value={t}>{t}</option>
                  ))}
                </select>
                <ChevronDown className="pointer-events-none absolute right-3 top-2.5 h-4 w-4 text-gray-500" />
              </div>
            </div>

            {/* Description */}
            <div>
              <label className="mb-1.5 block text-xs font-medium text-gray-400">Description</label>
              <textarea
                value={obsDesc}
                onChange={(e) => setObsDesc(e.target.value)}
                rows={3}
                placeholder="Describe what you observed…"
                className="w-full rounded-lg border border-gray-700 bg-gray-800 px-3 py-2 text-sm text-gray-200 placeholder:text-gray-500 focus:border-earth-500 focus:outline-none"
              />
            </div>

            {/* Location */}
            <div>
              <label className="mb-1.5 block text-xs font-medium text-gray-400">Location</label>
              <div className="grid grid-cols-2 gap-2">
                <div className="relative">
                  <MapPin className="absolute left-2.5 top-2 h-3.5 w-3.5 text-gray-500" />
                  <input
                    type="text"
                    placeholder="Latitude"
                    value={obsLat}
                    onChange={(e) => setObsLat(e.target.value)}
                    className="w-full rounded-lg border border-gray-700 bg-gray-800 py-1.5 pl-8 pr-3 text-sm text-gray-200 placeholder:text-gray-500 focus:border-earth-500 focus:outline-none"
                  />
                </div>
                <input
                  type="text"
                  placeholder="Longitude"
                  value={obsLng}
                  onChange={(e) => setObsLng(e.target.value)}
                  className="w-full rounded-lg border border-gray-700 bg-gray-800 px-3 py-1.5 text-sm text-gray-200 placeholder:text-gray-500 focus:border-earth-500 focus:outline-none"
                />
              </div>
            </div>

            {/* Photo upload placeholder */}
            <div>
              <label className="mb-1.5 block text-xs font-medium text-gray-400">Photo</label>
              <div className="flex items-center justify-center rounded-lg border-2 border-dashed border-gray-700 px-4 py-6 transition-colors hover:border-gray-600">
                <div className="text-center">
                  <Camera className="mx-auto h-8 w-8 text-gray-600" />
                  <p className="mt-2 text-xs text-gray-500">Click to upload or drag &amp; drop</p>
                  <p className="text-[10px] text-gray-600">PNG, JPG up to 10MB</p>
                </div>
              </div>
            </div>

            <button
              type="submit"
              className="flex w-full items-center justify-center gap-2 rounded-lg bg-earth-500 px-4 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-earth-600"
            >
              <Send className="h-4 w-4" />
              Submit Observation
            </button>
          </form>
        </div>

        {/* Community observations map view */}
        <div className="card">
          <h3 className="mb-4 text-sm font-semibold text-gray-300">Community Observations</h3>
          {/* Placeholder map area */}
          <div className="relative mb-4 h-48 overflow-hidden rounded-lg bg-gray-800">
            <div className="absolute inset-0 bg-gradient-to-br from-ocean-900/40 to-earth-900/40" />
            <div className="absolute inset-0 flex items-center justify-center">
              <span className="text-xs text-gray-500">Interactive Map View</span>
            </div>
            {/* Observation pins */}
            {communityObservations.slice(0, 4).map((obs, i) => (
              <div
                key={obs.id}
                className="absolute"
                style={{ top: `${25 + i * 15}%`, left: `${15 + i * 18}%` }}
              >
                <div className={cn(
                  'h-3 w-3 rounded-full ring-2 ring-gray-900',
                  obs.verified ? 'bg-earth-400' : 'bg-yellow-400'
                )} />
              </div>
            ))}
          </div>

          {/* Observations list */}
          <div className="space-y-2.5">
            {communityObservations.map((obs) => (
              <div key={obs.id} className="flex items-start gap-3 rounded-lg bg-gray-800/50 px-3 py-2.5">
                <div className={cn(
                  'mt-0.5 h-2.5 w-2.5 shrink-0 rounded-full',
                  obs.verified ? 'bg-earth-400' : 'bg-yellow-400'
                )} />
                <div className="min-w-0 flex-1">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-medium text-gray-200">@{obs.user}</span>
                    <span className="text-[10px] text-gray-500">{obs.date}</span>
                  </div>
                  <p className="mt-0.5 truncate text-xs text-gray-400">{obs.desc}</p>
                  <div className="mt-1 flex items-center gap-3">
                    <span className="rounded-full bg-gray-700 px-2 py-0.5 text-[10px] text-gray-400">{obs.type}</span>
                    <span className="flex items-center gap-1 text-[10px] text-gray-500">
                      <Star className="h-2.5 w-2.5" /> {obs.upvotes}
                    </span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Leaderboard + Campaigns */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        {/* Leaderboard */}
        <div className="card">
          <div className="mb-4 flex items-center gap-2">
            <Trophy className="h-4 w-4 text-yellow-400" />
            <h3 className="text-sm font-semibold text-gray-300">Leaderboard</h3>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="border-b border-gray-800 text-left text-xs text-gray-500">
                  <th className="pb-2 font-medium">Rank</th>
                  <th className="pb-2 font-medium">User</th>
                  <th className="pb-2 font-medium">Observations</th>
                  <th className="pb-2 font-medium">Score</th>
                  <th className="pb-2 font-medium">Badge</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-gray-800/50">
                {leaderboard.map((entry) => (
                  <tr key={entry.rank} className="text-gray-300">
                    <td className="py-2">
                      <span className={cn(
                        'flex h-6 w-6 items-center justify-center rounded-full text-xs font-bold',
                        entry.rank === 1 ? 'bg-yellow-500/20 text-yellow-400' :
                        entry.rank === 2 ? 'bg-gray-400/20 text-gray-300' :
                        entry.rank === 3 ? 'bg-orange-500/20 text-orange-400' :
                        'bg-gray-800 text-gray-500'
                      )}>
                        {entry.rank}
                      </span>
                    </td>
                    <td className="py-2 font-medium">@{entry.username}</td>
                    <td className="py-2 font-mono text-xs">{entry.observations}</td>
                    <td className="py-2 font-mono text-xs text-earth-400">{entry.score.toLocaleString()}</td>
                    <td className="py-2 text-xs">{entry.badge}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Active campaigns */}
        <div className="space-y-4">
          <div className="flex items-center gap-2">
            <Megaphone className="h-4 w-4 text-purple-400" />
            <h3 className="text-sm font-semibold text-gray-300">Active Campaigns</h3>
          </div>
          {campaigns.map((c) => {
            const progress = Math.round((c.observations / c.goal) * 100);
            return (
              <div key={c.id} className="card transition-all hover:border-gray-600">
                <div className="mb-2 flex items-start justify-between">
                  <div>
                    <h4 className="text-sm font-semibold text-gray-200">{c.title}</h4>
                    <p className="mt-0.5 text-xs text-gray-500">{c.desc}</p>
                  </div>
                  <span className="shrink-0 rounded-full bg-purple-500/10 px-2 py-0.5 text-[10px] font-medium text-purple-400">
                    {c.region}
                  </span>
                </div>
                <div className="mb-2 flex items-center gap-4 text-[11px] text-gray-500">
                  <span className="flex items-center gap-1">
                    <Calendar className="h-3 w-3" /> {c.start} → {c.end}
                  </span>
                  <span className="flex items-center gap-1">
                    <Users className="h-3 w-3" /> {c.participants}
                  </span>
                  <span className="flex items-center gap-1">
                    <Target className="h-3 w-3" /> {c.observations.toLocaleString()} / {c.goal.toLocaleString()}
                  </span>
                </div>
                <div className="h-1.5 rounded-full bg-gray-800">
                  <div
                    className="h-1.5 rounded-full bg-purple-500 transition-all"
                    style={{ width: `${Math.min(progress, 100)}%` }}
                  />
                </div>
                <span className="mt-1 block text-right text-[10px] text-gray-500">{progress}% complete</span>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
