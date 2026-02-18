'use client';

import { Search, Bell, User, Wifi } from 'lucide-react';
import { cn } from '@/lib/utils';

export function Header() {
  return (
    <header className="flex h-16 items-center justify-between border-b border-gray-800 bg-gray-950/80 px-6 backdrop-blur-sm">
      {/* Breadcrumb / Search */}
      <div className="flex items-center gap-4">
        <div className="relative">
          <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-gray-500" />
          <input
            type="text"
            placeholder="Search data, predictions, locations..."
            className="h-9 w-80 rounded-lg border border-gray-700 bg-gray-900 pl-10 pr-4 text-sm text-gray-200 placeholder-gray-500 focus:border-earth-500 focus:outline-none focus:ring-1 focus:ring-earth-500"
          />
        </div>
      </div>

      {/* Right side */}
      <div className="flex items-center gap-3">
        {/* Environment badge */}
        <span className="rounded-full bg-yellow-500/10 px-2.5 py-0.5 text-xs font-medium text-yellow-400">
          DEV
        </span>

        {/* System status */}
        <div className="flex items-center gap-1.5 rounded-lg bg-earth-500/10 px-2.5 py-1.5">
          <Wifi className="h-3.5 w-3.5 text-earth-400" />
          <span className="text-xs font-medium text-earth-400">Online</span>
        </div>

        {/* Notifications */}
        <button
          className={cn(
            'relative rounded-lg p-2 text-gray-400 transition-colors hover:bg-gray-800 hover:text-gray-200'
          )}
        >
          <Bell className="h-5 w-5" />
          <span className="absolute right-1.5 top-1.5 h-2 w-2 rounded-full bg-red-500" />
        </button>

        {/* User avatar */}
        <button className="flex items-center gap-2 rounded-lg p-1.5 text-gray-400 transition-colors hover:bg-gray-800 hover:text-gray-200">
          <div className="flex h-8 w-8 items-center justify-center rounded-full bg-earth-600 text-sm font-bold text-white">
            <User className="h-4 w-4" />
          </div>
        </button>
      </div>
    </header>
  );
}
