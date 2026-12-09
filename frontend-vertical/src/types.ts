export interface CityPairRecord {
  rank: number;
  city_pair: string;
  adep: string;
  ades: string;
  dominant_ac_type: string;
  flights: number;
  weather_flights: number;
  avg_flown_fl: number;
  avg_optimal_fl: number;
  avg_cruise_cap_fl: number;
  cco_score_pct: number;
  cdo_score_pct: number;
  vertical_efficiency_pct: number;
  fuel_saved_tonnes: number;
  co2_saved_tonnes: number;
  fuel_cost_saved_eur: number;
  air_time_saved_hours: number;
}

export interface CityPairsSummary {
  total_city_pairs: number;
  total_flights: number;
  total_fuel_saved_tonnes: number;
  total_co2_saved_tonnes: number;
  total_fuel_cost_saved_eur: number;
  avg_cco_score_pct: number;
  avg_cdo_score_pct: number;
  avg_cruise_cap_fl: number;
  metar_verified_airports?: number;
  metar_verified_airport_days?: number;
}

export interface FIRVerticalRecord {
  rank: number;
  fir_id: string;
  flights_in_fir: number;
  non_wx_flights: number;
  avg_dwell_min: number;
  cruise_capped_flights: number;
  cruise_cap_rate_pct: number;
  avg_cruise_cap_fl: number;
  climb_level_offs_sample: number;
  descent_level_offs_sample: number;
  band_fl50_120: number;
  band_fl120_180: number;
  band_fl180_245: number;
  interruption_index: number;
}

export interface VerticalFlightRecord {
  ectrl_id: number;
  period: string;
  callsign: string;
  actual_off_block_time?: string;
  adep: string;
  ades: string;
  ac_type: string;
  ac_operator: string;
  flown_cruise_fl: number;
  optimal_cruise_fl: number;
  cruise_cap_fl: number;
  holding_min: number;
  planned_fuel_kg: number;
  actual_fuel_kg: number;
  ideal_fuel_kg: number;
  fuel_saved_kg: number;
  co2_saved_kg: number;
  fuel_cost_saved_eur: number;
  air_time_saved_min: number;
  weather_impacted: boolean;
  weather_status?: 'confirmed_weather' | 'unconfirmed_delay' | 'pending_metar' | 'procedural';
  weather_note?: string;
}

export interface VSDPoint {
  distance_nm: number;
  flight_level: number;
  latitude?: number;
  longitude?: number;
  time_over: string;
}

export interface VSDEvent {
  distance_nm: number;
  flight_level: number;
  latitude?: number;
  longitude?: number;
  label: string;
}

export interface FlightVSDResponse {
  period: string;
  ectrl_id: number;
  summary: {
    callsign: string;
    adep: string;
    ades: string;
    ac_type: string;
    ac_operator: string;
    flown_cruise_fl: number;
    optimal_cruise_fl: number;
    planned_fuel_kg: number;
    actual_fuel_kg: number;
    ideal_fuel_kg: number;
    fuel_saved_kg: number;
    co2_saved_kg: number;
    fuel_cost_saved_eur: number;
    air_time_saved_min: number;
    holding_actual_min: number;
    cco_score_pct: number;
    cdo_score_pct: number;
    weather_impacted: boolean;
  };
  curves: {
    planned: VSDPoint[];
    actual: VSDPoint[];
    ideal: VSDPoint[];
  };
  events: VSDEvent[];
}

export interface FIRVerticalGeoCollection {
  type: 'FeatureCollection';
  period: string;
  count: number;
  features: Array<{
    type: 'Feature';
    properties: {
      fir_id: string;
      interruption_index: number;
      cruise_cap_rate_pct: number;
      climb_level_offs_sample: number;
      descent_level_offs_sample: number;
    };
    geometry: GeoJSON.Geometry;
  }>;
}

export interface FIREvolutionPoint {
  period: string;
  flights_in_fir: number;
  avg_dwell_min: number;
  cruise_capped_flights: number;
  cruise_cap_rate_pct: number;
  avg_cruise_cap_fl: number;
  climb_level_offs_sample: number;
  descent_level_offs_sample: number;
  band_fl50_120: number;
  band_fl120_180: number;
  band_fl180_245: number;
  interruption_index: number;
}

export interface FIREvolutionResponse {
  fir_id: string;
  months_count: number;
  series: FIREvolutionPoint[];
}

export interface MetarObservation {
  station: string;
  valid_time: string;
  raw_metar: string;
  temp_c: number | null;
  dewpoint_c: number | null;
  wind_dir_deg: number | null;
  wind_speed_kts: number | null;
  wind_gust_kts: number | null;
  visibility_sm: number | null;
  ceiling_ft: number | null;
  flight_category: string | null;
  weather_phenomena?: string | null;
  is_fallback_earlier?: boolean;
  stale_hours?: number;
}

export interface MetarHistoryItem {
  valid_time: string;
  hours_before: number;
  flight_category: string | null;
  wind_dir_deg: number | null;
  wind_speed_kts: number | null;
  wind_gust_kts: number | null;
  visibility_sm: number | null;
  ceiling_ft: number | null;
  raw_metar: string;
}

export interface FlightWeatherResponse {
  period: string;
  ectrl_id: number;
  adep: string;
  ades: string;
  dep_delay_min: number | null;
  arr_delay_min: number | null;
  dep_metar: MetarObservation | null;
  arr_metar: MetarObservation | null;
  adverse_weather_detected: boolean;
  weather_attribution_reasons: string[];
  knock_on_weather_detected?: boolean;
  knock_on_reasons?: string[];
  dep_history_6h?: MetarHistoryItem[];
  arr_history_6h?: MetarHistoryItem[];
  destination_runway_impact: Array<{
    runway_ident: string;
    headwind_kts: number;
    crosswind_kts: number;
    tailwind_kts?: number;
  }>;
}
