import type {
  CityPairRecord,
  CityPairsSummary,
  FIREvolutionResponse,
  FIRVerticalGeoCollection,
  FIRVerticalRecord,
  FlightVSDResponse,
  FlightWeatherResponse,
  VerticalFlightRecord,
} from '../types';

const API_BASE =
  typeof window !== 'undefined' && (window.location.port === '5173' || window.location.port === '5174' || window.location.port === '5175')
    ? 'http://localhost:8000'
    : typeof window !== 'undefined'
    ? window.location.origin
    : 'http://localhost:8000';

const BASE = `${API_BASE}/api/v1/vertical-optimiser`;

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url, { signal: AbortSignal.timeout(15000) });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  }
  return res.json() as Promise<T>;
}

export function fetchVerticalPeriods(): Promise<{ default_period: string; periods: string[] }> {
  return getJson(`${BASE}/periods`);
}

export interface VerticalApiFormulaOverrides {
  levelOffFuelKg?: number;
  cruiseBurnShare?: number;
  capPenaltyPerFl?: number;
  maxCapPenalty?: number;
  holdFuelKgPerMin?: number;
  co2PerKgFuel?: number;
  jetAEurPerKg?: number;
  interruptionLvlWeight?: number;
  interruptionCapWeight?: number;
}

function appendVerticalOverrides(q: URLSearchParams, o?: VerticalApiFormulaOverrides) {
  if (!o) return;
  if (o.levelOffFuelKg !== undefined) q.set('level_off_fuel_kg', String(o.levelOffFuelKg));
  if (o.cruiseBurnShare !== undefined) q.set('cruise_burn_share', String(o.cruiseBurnShare));
  if (o.capPenaltyPerFl !== undefined) q.set('cap_penalty_per_fl', String(o.capPenaltyPerFl));
  if (o.maxCapPenalty !== undefined) q.set('max_cap_penalty', String(o.maxCapPenalty));
  if (o.holdFuelKgPerMin !== undefined) q.set('hold_fuel_kg_per_min', String(o.holdFuelKgPerMin));
  if (o.co2PerKgFuel !== undefined) q.set('co2_per_kg_fuel', String(o.co2PerKgFuel));
  if (o.jetAEurPerKg !== undefined) q.set('jet_a_eur_per_kg', String(o.jetAEurPerKg));
  if (o.interruptionLvlWeight !== undefined) q.set('interruption_lvl_weight', String(o.interruptionLvlWeight));
  if (o.interruptionCapWeight !== undefined) q.set('interruption_cap_weight', String(o.interruptionCapWeight));
}

export function fetchCityPairs(params: {
  period: string;
  excludeWeatherHours: boolean;
  airport?: string;
  acType?: string;
  search?: string;
  limit?: number;
  overrides?: VerticalApiFormulaOverrides;
}): Promise<{ period: string; count: number; summary: CityPairsSummary; city_pairs: CityPairRecord[] }> {
  const q = new URLSearchParams({
    period: params.period,
    exclude_weather_hours: String(params.excludeWeatherHours),
    limit: String(params.limit ?? 150),
  });
  if (params.airport && params.airport.trim()) q.set('airport', params.airport.trim().toUpperCase());
  if (params.acType && params.acType !== 'ALL') q.set('ac_type', params.acType);
  if (params.search && params.search.trim()) q.set('search', params.search.trim());
  appendVerticalOverrides(q, params.overrides);
  return getJson(`${BASE}/city-pairs?${q}`);
}

export function fetchVerticalFirs(
  period: string,
  overrides?: VerticalApiFormulaOverrides
): Promise<{ period: string; count: number; firs: FIRVerticalRecord[] }> {
  const q = new URLSearchParams({ period, limit: '80' });
  appendVerticalOverrides(q, overrides);
  return getJson(`${BASE}/firs?${q}`);
}

export function fetchVerticalFirGeometries(
  period: string,
  overrides?: VerticalApiFormulaOverrides
): Promise<FIRVerticalGeoCollection> {
  const q = new URLSearchParams({ period });
  appendVerticalOverrides(q, overrides);
  return getJson(`${BASE}/firs/geometry?${q}`);
}

export function fetchCityPairFlights(params: {
  adep: string;
  ades: string;
  period: string;
  date?: string;
  excludeWeatherHours: boolean;
  limit?: number;
  overrides?: VerticalApiFormulaOverrides;
}): Promise<{ period: string; adep: string; ades: string; count: number; flights: VerticalFlightRecord[] }> {
  const q = new URLSearchParams({
    period: params.period,
    exclude_weather_hours: String(params.excludeWeatherHours),
    limit: String(params.limit ?? 100),
  });
  if (params.date && params.date.trim()) q.set('date', params.date.trim());
  appendVerticalOverrides(q, params.overrides);
  return getJson(`${BASE}/city-pairs/${encodeURIComponent(params.adep)}/${encodeURIComponent(params.ades)}/flights?${q}`);
}

export function fetchFlightVSD(
  ectrlId: number,
  period: string,
  overrides?: VerticalApiFormulaOverrides
): Promise<FlightVSDResponse> {
  const q = new URLSearchParams({ period });
  appendVerticalOverrides(q, overrides);
  return getJson(`${BASE}/flights/${ectrlId}/vsd?${q}`);
}

export function fetchFirEvolution(firId: string): Promise<FIREvolutionResponse> {
  return getJson(`${BASE}/firs/${encodeURIComponent(firId)}/evolution`);
}

export function fetchFlightWeather(ectrlId: number, period: string): Promise<FlightWeatherResponse> {
  return getJson(`${BASE}/flights/${ectrlId}/weather?period=${encodeURIComponent(period)}`);
}
