const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000/api/v1';

export async function fetchApi<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      ...options?.headers,
    },
  });
  if (!response.ok) {
    throw new Error(`API Error: ${response.status} ${response.statusText}`);
  }
  return response.json();
}

export const api = {
  health: () => fetchApi('/health'),

  data: {
    sources: (params?: Record<string, string>) =>
      fetchApi('/data/sources?' + new URLSearchParams(params)),
    records: (params?: Record<string, string>) =>
      fetchApi('/data/records?' + new URLSearchParams(params)),
  },

  predictions: {
    predict: (body: object) =>
      fetchApi('/predictions/predict', { method: 'POST', body: JSON.stringify(body) }),
    list: () => fetchApi('/predictions/history'),
    models: () => fetchApi('/predictions/models'),
  },

  scenarios: {
    simulate: (body: object) =>
      fetchApi('/scenarios/simulate', { method: 'POST', body: JSON.stringify(body) }),
    templates: () => fetchApi('/scenarios/templates'),
  },

  citizen: {
    observations: (params?: Record<string, string>) =>
      fetchApi('/citizen/observations?' + new URLSearchParams(params)),
    submit: (body: object) =>
      fetchApi('/citizen/observations', { method: 'POST', body: JSON.stringify(body) }),
    leaderboard: () => fetchApi('/citizen/leaderboard'),
  },
};
