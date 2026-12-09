import type {
  BoundaryGeometryCollection,
  BoundaryPairRecord,
  CountrySummaryRecord,
  FIRGeometryCollection,
  FIRSummaryRecord,
  FlightCrossingRecord,
  FlightFRADetailResponse,
  ForecastResponse,
  FRAOverviewResponse,
  MonthlySeriesResponse,
} from '../types';

const API_BASE =
  typeof window !== 'undefined' && (window.location.port === '5173' || window.location.port === '5174')
    ? 'http://localhost:8000'
    : typeof window !== 'undefined'
    ? window.location.origin
    : 'http://localhost:8000';

const BASE = `${API_BASE}/api/v1/fra-dashboard`;

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url, { signal: AbortSignal.timeout(10000) });
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  }
  return res.json() as Promise<T>;
}

function appendFormulaParams(
  q: URLSearchParams,
  params: {
    kgFuelPerNm?: number;
    co2PerKgFuel?: number;
    jetAEurPerKg?: number;
    safLifecycleReduction?: number;
  }
) {
  if (params.kgFuelPerNm !== undefined) q.set('kg_fuel_per_nm', String(params.kgFuelPerNm));
  if (params.co2PerKgFuel !== undefined) q.set('co2_per_kg_fuel', String(params.co2PerKgFuel));
  if (params.jetAEurPerKg !== undefined) q.set('jet_a_eur_per_kg', String(params.jetAEurPerKg));
  if (params.safLifecycleReduction !== undefined) q.set('saf_lifecycle_reduction', String(params.safLifecycleReduction));
}

export function fetchOverview(params: {
  realizationRate: number;
  cruiseTasKts: number;
  crossBorderOnly: boolean;
  kgFuelPerNm?: number;
  co2PerKgFuel?: number;
  jetAEurPerKg?: number;
}): Promise<FRAOverviewResponse> {
  const q = new URLSearchParams({
    realization_rate: String(params.realizationRate),
    cruise_tas_kts: String(params.cruiseTasKts),
    cross_border_only: String(params.crossBorderOnly),
  });
  appendFormulaParams(q, params);
  return getJson<FRAOverviewResponse>(`${BASE}/overview?${q}`);
}

export function fetchFirs(params: {
  realizationRate: number;
  cruiseTasKts: number;
  crossBorderOnly: boolean;
  kgFuelPerNm?: number;
  co2PerKgFuel?: number;
  jetAEurPerKg?: number;
}): Promise<{ count: number; firs: FIRSummaryRecord[] }> {
  const q = new URLSearchParams({
    realization_rate: String(params.realizationRate),
    cruise_tas_kts: String(params.cruiseTasKts),
    cross_border_only: String(params.crossBorderOnly),
  });
  appendFormulaParams(q, params);
  return getJson<{ count: number; firs: FIRSummaryRecord[] }>(`${BASE}/firs?${q}`);
}

export function fetchCountries(params: {
  realizationRate: number;
  cruiseTasKts: number;
  crossBorderOnly: boolean;
  kgFuelPerNm?: number;
  co2PerKgFuel?: number;
  jetAEurPerKg?: number;
}): Promise<{ count: number; countries: CountrySummaryRecord[] }> {
  const q = new URLSearchParams({
    realization_rate: String(params.realizationRate),
    cruise_tas_kts: String(params.cruiseTasKts),
    cross_border_only: String(params.crossBorderOnly),
  });
  appendFormulaParams(q, params);
  return getJson<{ count: number; countries: CountrySummaryRecord[] }>(`${BASE}/countries?${q}`);
}

export function fetchBoundaries(params: {
  fir?: string | null;
  country?: string | null;
  realizationRate: number;
  cruiseTasKts: number;
  crossBorderOnly: boolean;
  minCrossings?: number;
  limit?: number;
  kgFuelPerNm?: number;
  co2PerKgFuel?: number;
  jetAEurPerKg?: number;
}): Promise<{ count: number; boundaries: BoundaryPairRecord[] }> {
  const q = new URLSearchParams({
    realization_rate: String(params.realizationRate),
    cruise_tas_kts: String(params.cruiseTasKts),
    cross_border_only: String(params.crossBorderOnly),
    min_crossings: String(params.minCrossings ?? 1000),
    limit: String(params.limit ?? 150),
  });
  appendFormulaParams(q, params);
  if (params.country && params.country !== 'ALL') {
    q.set('country', params.country);
  }
  if (params.fir && params.fir !== 'ALL') {
    q.set('fir', params.fir);
  }
  return getJson<{ count: number; boundaries: BoundaryPairRecord[] }>(`${BASE}/boundaries?${q}`);
}

export function fetchMonthlySeries(params: {
  pairId: string;
  realizationRate: number;
  cruiseTasKts: number;
  crossBorderOnly: boolean;
  kgFuelPerNm?: number;
  co2PerKgFuel?: number;
  jetAEurPerKg?: number;
}): Promise<MonthlySeriesResponse> {
  const q = new URLSearchParams({
    realization_rate: String(params.realizationRate),
    cruise_tas_kts: String(params.cruiseTasKts),
    cross_border_only: String(params.crossBorderOnly),
  });
  appendFormulaParams(q, params);
  return getJson<MonthlySeriesResponse>(`${BASE}/boundaries/${encodeURIComponent(params.pairId)}/monthly?${q}`);
}

export function fetchForecast(params: {
  pairId: string;
  realizationRate: number;
  trafficGrowthPct: number;
  fuelRegime: string;
  cruiseTasKts: number;
  crossBorderOnly: boolean;
  kgFuelPerNm?: number;
  co2PerKgFuel?: number;
  jetAEurPerKg?: number;
  safLifecycleReduction?: number;
}): Promise<ForecastResponse> {
  const q = new URLSearchParams({
    realization_rate: String(params.realizationRate),
    traffic_growth_pct: String(params.trafficGrowthPct),
    fuel_regime: params.fuelRegime,
    cruise_tas_kts: String(params.cruiseTasKts),
    cross_border_only: String(params.crossBorderOnly),
  });
  appendFormulaParams(q, params);
  return getJson<ForecastResponse>(`${BASE}/boundaries/${encodeURIComponent(params.pairId)}/forecast?${q}`);
}

export function fetchFirGeometry(firId: string, country?: string | null): Promise<FIRGeometryCollection> {
  const q = new URLSearchParams();
  if (country && country !== 'ALL') {
    q.set('country', country);
  }
  const qs = q.toString();
  return getJson<FIRGeometryCollection>(`${BASE}/firs/${encodeURIComponent(firId)}/geometry${qs ? `?${qs}` : ''}`);
}

export function fetchBoundaryGeometries(params: {
  fir?: string | null;
  country?: string | null;
  realizationRate: number;
  cruiseTasKts: number;
  crossBorderOnly: boolean;
  limit?: number;
  kgFuelPerNm?: number;
  co2PerKgFuel?: number;
  jetAEurPerKg?: number;
}): Promise<BoundaryGeometryCollection> {
  const q = new URLSearchParams({
    realization_rate: String(params.realizationRate),
    cruise_tas_kts: String(params.cruiseTasKts),
    cross_border_only: String(params.crossBorderOnly),
    limit: String(params.limit ?? 150),
  });
  appendFormulaParams(q, params);
  if (params.country && params.country !== 'ALL') {
    q.set('country', params.country);
  }
  if (params.fir && params.fir !== 'ALL') {
    q.set('fir', params.fir);
  }
  return getJson<BoundaryGeometryCollection>(`${BASE}/boundaries/geometry?${q}`);
}

export function fetchFlightsForDay(params: {
  date: string;
  country?: string | null;
  fir?: string | null;
  pairId?: string | null;
  adep?: string;
  ades?: string;
  minFl?: number;
  realizationRate: number;
  cruiseTasKts: number;
  limit?: number;
}): Promise<{ date: string; period: string; min_fl: number; count: number; flights: FlightCrossingRecord[] }> {
  const q = new URLSearchParams({
    date: params.date,
    min_fl: String(params.minFl ?? 305),
    realization_rate: String(params.realizationRate),
    cruise_tas_kts: String(params.cruiseTasKts),
    limit: String(params.limit ?? 80),
  });
  if (params.country && params.country !== 'ALL') q.set('country', params.country);
  if (params.fir && params.fir !== 'ALL') q.set('fir', params.fir);
  if (params.pairId && params.pairId !== 'ALL') q.set('pair_id', params.pairId);
  if (params.adep && params.adep.trim()) q.set('adep', params.adep.trim().toUpperCase());
  if (params.ades && params.ades.trim()) q.set('ades', params.ades.trim().toUpperCase());
  return getJson(`${BASE}/flights?${q}`);
}

export function fetchFlightDetail(params: {
  period: string;
  ectrlId: number;
  realizationRate: number;
  cruiseTasKts: number;
}): Promise<FlightFRADetailResponse> {
  const q = new URLSearchParams({
    realization_rate: String(params.realizationRate),
    cruise_tas_kts: String(params.cruiseTasKts),
  });
  return getJson<FlightFRADetailResponse>(`${BASE}/flights/${params.period}/${params.ectrlId}?${q}`);
}
