'use client';

import { TrendingUp, TrendingDown, Minus } from 'lucide-react';
import { cn } from '@/lib/utils';

interface StatCardProps {
  title: string;
  value: string | number;
  unit?: string;
  change?: number;
  changeLabel?: string;
  icon: React.ReactNode;
  color?: 'green' | 'blue' | 'red' | 'yellow' | 'purple';
}

const colorMap = {
  green: 'bg-earth-500/10 text-earth-400',
  blue: 'bg-ocean-500/10 text-ocean-400',
  red: 'bg-red-500/10 text-red-400',
  yellow: 'bg-yellow-500/10 text-yellow-400',
  purple: 'bg-purple-500/10 text-purple-400',
};

export function StatCard({
  title,
  value,
  unit,
  change,
  changeLabel,
  icon,
  color = 'green',
}: StatCardProps) {
  const trendIcon =
    change === undefined || change === 0 ? (
      <Minus className="h-3.5 w-3.5" />
    ) : change > 0 ? (
      <TrendingUp className="h-3.5 w-3.5" />
    ) : (
      <TrendingDown className="h-3.5 w-3.5" />
    );

  const trendColor =
    change === undefined || change === 0
      ? 'text-gray-400'
      : change > 0
        ? 'text-red-400'
        : 'text-earth-400';

  return (
    <div className="card group transition-all hover:border-gray-700">
      <div className="flex items-start justify-between">
        <div className="space-y-2">
          <p className="stat-label">{title}</p>
          <div className="flex items-baseline gap-1.5">
            <span className="stat-value">{value}</span>
            {unit && (
              <span className="text-sm font-medium text-gray-500">{unit}</span>
            )}
          </div>
        </div>
        <div className={cn('rounded-lg p-2.5', colorMap[color])}>{icon}</div>
      </div>

      {change !== undefined && (
        <div className="mt-3 flex items-center gap-1.5">
          <div className={cn('flex items-center gap-0.5', trendColor)}>
            {trendIcon}
            <span className="text-sm font-medium">
              {Math.abs(change).toFixed(1)}%
            </span>
          </div>
          {changeLabel && (
            <span className="text-xs text-gray-500">{changeLabel}</span>
          )}
        </div>
      )}
    </div>
  );
}
