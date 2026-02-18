import { create } from 'zustand';

interface AppState {
  sidebarCollapsed: boolean;
  selectedModality: string | null;
  mapCenter: [number, number];
  mapZoom: number;
  timeRange: { start: Date; end: Date };
  toggleSidebar: () => void;
  setModality: (modality: string | null) => void;
  setMapView: (center: [number, number], zoom: number) => void;
  setTimeRange: (start: Date, end: Date) => void;
}

export const useAppStore = create<AppState>((set) => ({
  sidebarCollapsed: false,
  selectedModality: null,
  mapCenter: [0, 20],
  mapZoom: 2,
  timeRange: {
    start: new Date(Date.now() - 30 * 24 * 60 * 60 * 1000),
    end: new Date(),
  },
  toggleSidebar: () =>
    set((state) => ({ sidebarCollapsed: !state.sidebarCollapsed })),
  setModality: (modality) => set({ selectedModality: modality }),
  setMapView: (center, zoom) => set({ mapCenter: center, mapZoom: zoom }),
  setTimeRange: (start, end) => set({ timeRange: { start, end } }),
}));
