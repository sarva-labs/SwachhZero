'use client';

import { useState, useMemo } from 'react';
import { Play, Pause, SkipBack, SkipForward } from 'lucide-react';
import { format } from 'date-fns';

interface TimeSliderProps {
  startDate: Date;
  endDate: Date;
  onChange?: (date: Date) => void;
}

export function TimeSlider({ startDate, endDate, onChange }: TimeSliderProps) {
  const totalMs = endDate.getTime() - startDate.getTime();
  const [progress, setProgress] = useState(100);
  const [playing, setPlaying] = useState(false);

  const currentDate = useMemo(() => {
    const ms = startDate.getTime() + (totalMs * progress) / 100;
    return new Date(ms);
  }, [startDate, totalMs, progress]);

  const handleSliderChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const value = Number(e.target.value);
    setProgress(value);
    const ms = startDate.getTime() + (totalMs * value) / 100;
    onChange?.(new Date(ms));
  };

  const stepBack = () => {
    const newVal = Math.max(0, progress - 5);
    setProgress(newVal);
  };

  const stepForward = () => {
    const newVal = Math.min(100, progress + 5);
    setProgress(newVal);
  };

  return (
    <div className="rounded-xl border border-gray-700 bg-gray-900/95 p-4 backdrop-blur-sm">
      <div className="mb-2 flex items-center justify-between text-xs text-gray-400">
        <span>{format(startDate, 'MMM dd, yyyy')}</span>
        <span className="font-mono text-sm font-semibold text-gray-200">
          {format(currentDate, 'MMM dd, yyyy HH:mm')}
        </span>
        <span>{format(endDate, 'MMM dd, yyyy')}</span>
      </div>

      <input
        type="range"
        min="0"
        max="100"
        value={progress}
        onChange={handleSliderChange}
        className="h-1.5 w-full cursor-pointer appearance-none rounded-full bg-gray-700 accent-earth-500"
      />

      <div className="mt-3 flex items-center justify-center gap-2">
        <button
          onClick={stepBack}
          className="rounded-lg p-1.5 text-gray-400 transition-colors hover:bg-gray-800 hover:text-gray-200"
        >
          <SkipBack className="h-4 w-4" />
        </button>
        <button
          onClick={() => setPlaying(!playing)}
          className="rounded-lg bg-earth-600 p-2 text-white transition-colors hover:bg-earth-500"
        >
          {playing ? (
            <Pause className="h-4 w-4" />
          ) : (
            <Play className="h-4 w-4" />
          )}
        </button>
        <button
          onClick={stepForward}
          className="rounded-lg p-1.5 text-gray-400 transition-colors hover:bg-gray-800 hover:text-gray-200"
        >
          <SkipForward className="h-4 w-4" />
        </button>
      </div>
    </div>
  );
}
