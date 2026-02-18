/** SwachhZero API type definitions matching backend schemas */

export interface HealthResponse {
  status: string;
  version: string;
  uptime: number;
}

export interface DataSource {
  id: string;
  name: string;
  modality: DataModality;
  status: 'active' | 'inactive' | 'error';
  lastSync: string;
  recordCount: number;
  description: string;
}

export type DataModality =
  | 'satellite'
  | 'sensor'
  | 'acoustic'
  | 'ocean'
  | 'atmosphere'
  | 'socioeconomic';

export interface DataRecord {
  id: string;
  sourceId: string;
  modality: DataModality;
  timestamp: string;
  location: GeoLocation;
  metadata: Record<string, unknown>;
  quality: number;
}

export interface GeoLocation {
  lat: number;
  lng: number;
  altitude?: number;
}

export interface BoundingBox {
  north: number;
  south: number;
  east: number;
  west: number;
}

export interface PredictionRequest {
  modelId: string;
  bbox: BoundingBox;
  startDate: string;
  endDate: string;
  predictionType: PredictionType;
  parameters?: Record<string, number>;
}

export type PredictionType =
  | 'deforestation'
  | 'air_quality'
  | 'temperature'
  | 'biodiversity'
  | 'ocean_health'
  | 'flood_risk';

export interface PredictionResult {
  id: string;
  modelId: string;
  predictionType: PredictionType;
  createdAt: string;
  bbox: BoundingBox;
  confidence: number;
  results: PredictionTimeSeries[];
  status: 'pending' | 'running' | 'completed' | 'failed';
}

export interface PredictionTimeSeries {
  timestamp: string;
  value: number;
  lower: number;
  upper: number;
}

export interface MLModel {
  id: string;
  name: string;
  version: string;
  type: PredictionType;
  accuracy: number;
  lastTrained: string;
  status: 'ready' | 'training' | 'error';
}

export interface ScenarioTemplate {
  id: string;
  name: string;
  description: string;
  parameters: ScenarioParameter[];
}

export interface ScenarioParameter {
  key: string;
  label: string;
  min: number;
  max: number;
  default: number;
  step: number;
  unit: string;
}

export interface ScenarioRequest {
  templateId: string;
  parameters: Record<string, number>;
  yearsToProject: number;
}

export interface ScenarioResult {
  id: string;
  templateId: string;
  templateName: string;
  parameters: Record<string, number>;
  projections: ScenarioProjection[];
}

export interface ScenarioProjection {
  year: number;
  temperature: number;
  co2: number;
  seaLevel: number;
  biodiversityIndex: number;
}

export interface CitizenObservation {
  id: string;
  userId: string;
  username: string;
  type: string;
  description: string;
  location: GeoLocation;
  imageUrl?: string;
  timestamp: string;
  verified: boolean;
  upvotes: number;
}

export interface LeaderboardEntry {
  rank: number;
  userId: string;
  username: string;
  observations: number;
  score: number;
  badge: string;
}

export interface Campaign {
  id: string;
  title: string;
  description: string;
  startDate: string;
  endDate: string;
  participants: number;
  observations: number;
  goal: number;
  region: string;
}

export interface SensorReading {
  timestamp: string;
  temperature: number;
  humidity: number;
  co2: number;
  pm25: number;
  aqi: number;
}

export interface KPIMetric {
  title: string;
  value: number;
  unit: string;
  change: number;
  changeLabel: string;
  color: 'green' | 'blue' | 'red' | 'yellow' | 'purple';
}
