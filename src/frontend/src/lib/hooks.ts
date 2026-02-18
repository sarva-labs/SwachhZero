'use client';

import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { api } from './api';
import type {
  DataSource,
  DataRecord,
  PredictionResult,
  MLModel,
  ScenarioTemplate,
  ScenarioResult,
  CitizenObservation,
  LeaderboardEntry,
  HealthResponse,
} from './types';

/** Health check */
export function useHealth() {
  return useQuery<HealthResponse>({
    queryKey: ['health'],
    queryFn: () => api.health() as Promise<HealthResponse>,
    refetchInterval: 30_000,
  });
}

/** Data sources */
export function useDataSources(params?: Record<string, string>) {
  return useQuery<DataSource[]>({
    queryKey: ['dataSources', params],
    queryFn: () => api.data.sources(params) as Promise<DataSource[]>,
  });
}

/** Data records */
export function useDataRecords(params?: Record<string, string>) {
  return useQuery<DataRecord[]>({
    queryKey: ['dataRecords', params],
    queryFn: () => api.data.records(params) as Promise<DataRecord[]>,
  });
}

/** ML models */
export function useModels() {
  return useQuery<MLModel[]>({
    queryKey: ['models'],
    queryFn: () => api.predictions.models() as Promise<MLModel[]>,
  });
}

/** Prediction history */
export function usePredictions() {
  return useQuery<PredictionResult[]>({
    queryKey: ['predictions'],
    queryFn: () => api.predictions.list() as Promise<PredictionResult[]>,
  });
}

/** Run a prediction */
export function useRunPrediction() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (body: object) => api.predictions.predict(body),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['predictions'] });
    },
  });
}

/** Scenario templates */
export function useScenarioTemplates() {
  return useQuery<ScenarioTemplate[]>({
    queryKey: ['scenarioTemplates'],
    queryFn: () => api.scenarios.templates() as Promise<ScenarioTemplate[]>,
  });
}

/** Run a scenario simulation */
export function useRunScenario() {
  return useMutation<ScenarioResult, Error, object>({
    mutationFn: (body) => api.scenarios.simulate(body) as Promise<ScenarioResult>,
  });
}

/** Citizen observations */
export function useObservations(params?: Record<string, string>) {
  return useQuery<CitizenObservation[]>({
    queryKey: ['observations', params],
    queryFn: () => api.citizen.observations(params) as Promise<CitizenObservation[]>,
  });
}

/** Submit observation */
export function useSubmitObservation() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (body: object) => api.citizen.submit(body),
    onSuccess: () => {
      queryClient.invalidateQueries({ queryKey: ['observations'] });
    },
  });
}

/** Leaderboard */
export function useLeaderboard() {
  return useQuery<LeaderboardEntry[]>({
    queryKey: ['leaderboard'],
    queryFn: () => api.citizen.leaderboard() as Promise<LeaderboardEntry[]>,
  });
}
