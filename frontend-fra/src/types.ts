export interface CounterfactualMetrics {
  realization_rate: number;
  detour_nm_saved: number;
  fuel_saved_tonnes: number;
  co2_mitigated_tonnes: number;
  cost_saved_eur: number;
  time_saved_min_per_flight: number;
  time_saved_hours_total: number;
}

export interface BoundaryPairRecord extends CounterfactualMetrics {
  pair_id: string;
  boundary_pair: string;
  fir_a: string;
  fir_b: string;
  fir_a_code: string;
  fir_b_code: string;
  country_a: string;
  country_b: string;
  is_cross_border: boolean;
  months_observed: number;
  total_crossings: number;
  raw_crossings: number;
  mean_detour_nm: number;
  directness_index_pct: number;
  detour_deviation_pct: number;
  avg_dwell_excess_min: number;
  deflection_angle_deg: number;
  fra_classification: string;
  fra_priority_score: number;
  priority_rank: number;
  lat_a: number | null;
  lon_a: number | null;
  lat_b: number | null;
  lon_b: number | null;
  pure_fra: CounterfactualMetrics;
  operational_fra: CounterfactualMetrics;
  operational_gap_hours: number;
  operational_gap_eur: number;
}

export interface FRAOverviewResponse {
  period_range: string;
  months_count: number;
  realization_rate: number;
  cruise_tas_kts: number;
  total_boundaries: number;
  prime_bottleneck_count: number;
  likely_fra_count: number;
  total_crossings: number;
  total_time_saved_hours: number;
  total_detour_nm_saved: number;
  total_fuel_saved_tonnes: number;
  total_co2_mitigated_tonnes: number;
  total_cost_saved_eur: number;
  pure_fra_total_cost_eur: number;
  pure_fra_total_hours: number;
  top_prime_boundaries: BoundaryPairRecord[];
}

export interface FIRSummaryRecord {
  fir_id: string;
  fir_code: string;
  country: string;
  centroid_lat: number | null;
  centroid_lon: number | null;
  interface_count: number;
  prime_interface_count: number;
  total_crossings: number;
  mean_detour_nm: number;
  avg_fra_bpi: number;
  max_fra_bpi: number;
  time_saved_hours_total: number;
  detour_nm_saved: number;
  fuel_saved_tonnes: number;
  co2_mitigated_tonnes: number;
  cost_saved_eur: number;
}

export interface MonthlyPoint extends CounterfactualMetrics {
  period: string;
  month_label: string;
  season: string;
  crossings: number;
  mean_detour_nm: number;
  directness_index_pct: number;
}

export interface MonthlySeriesResponse {
  pair_id: string;
  realization_rate: number;
  cruise_tas_kts: number;
  months: MonthlyPoint[];
}

export interface HorizonSnapshot {
  horizon_years: number;
  cumulative_crossings: number;
  cumulative_time_saved_hours: number;
  cumulative_detour_nm_saved: number;
  cumulative_fuel_saved_tonnes: number;
  cumulative_co2_gross_tonnes: number;
  cumulative_co2_net_tonnes: number;
  cumulative_cost_saved_eur: number;
  cumulative_cost_all_regimes_eur: Record<string, number>;
}

export interface YearlyForecastPoint {
  year_index: number;
  calendar_year: number;
  saf_mandate_pct: number;
  annual_crossings: number;
  annual_time_saved_hours: number;
  annual_fuel_saved_tonnes: number;
  annual_co2_gross_tonnes: number;
  annual_co2_net_tonnes: number;
  annual_cost_saved_eur: number;
  cumulative_time_saved_hours: number;
  cumulative_fuel_saved_tonnes: number;
  cumulative_co2_gross_tonnes: number;
  cumulative_co2_net_tonnes: number;
  cumulative_cost_saved_eur: number;
}

export interface ForecastResponse {
  pair_id: string;
  realization_rate: number;
  traffic_growth_pct: number;
  fuel_regime: string;
  fuel_escalation_pct: number;
  cruise_tas_kts: number;
  horizons: Record<'1y' | '5y' | '20y', HorizonSnapshot>;
  yearly_series: YearlyForecastPoint[];
}

export interface FIRGeometryCollection {
  type: 'FeatureCollection';
  requested_fir: string;
  features: Array<{
    type: 'Feature';
    properties: {
      fir_id: string;
      fir_code: string;
      role: 'selected' | 'adjacent';
      centroid_lat: number | null;
      centroid_lon: number | null;
    };
    geometry: GeoJSON.Geometry;
  }>;
}

export interface BoundaryGeometryCollection {
  type: 'FeatureCollection';
  count: number;
  features: Array<{
    type: 'Feature';
    properties: {
      pair_id: string;
      boundary_pair: string;
      country_a: string;
      country_b: string;
      fra_classification: string;
      fra_priority_score: number;
      total_crossings: number;
      mean_detour_nm: number;
      time_saved_min_per_flight: number;
      cost_saved_eur: number;
    };
    geometry: GeoJSON.Geometry;
  }>;
}

export interface CountrySummaryRecord {
  country: string;
  is_multinational: boolean;
  firs: string[];
  fir_count: number;
  interface_count: number;
  prime_interface_count: number;
  total_crossings: number;
  mean_detour_nm: number;
  avg_fra_bpi: number;
  time_saved_hours_total: number;
  detour_nm_saved: number;
  fuel_saved_tonnes: number;
  co2_mitigated_tonnes: number;
  cost_saved_eur: number;
  pure_fra_cost_saved_eur: number;
  per_fir_breakdown: FIRSummaryRecord[];
}

export interface FlightCrossingRecord {
  ectrl_id: number;
  period: string;
  adep: string;
  ades: string;
  ac_type: string;
  ac_operator: string;
  ac_reg: string;
  sample_crossing: string;
  requested_fl: number;
  max_actual_fl: number;
  fra_applicable: boolean;
  actual_off_block_time: string;
  actual_distance_nm: number;
  gcd_nm: number;
  excess_nm: number;
  actual_air_time_min: number;
  filed_air_time_min: number;
  fra_saved_nm: number;
  fra_time_saved_min: number;
  fra_fuel_saved_kg: number;
  fra_co2_saved_kg: number;
  fra_cost_saved_eur: number;
}

export interface FlightFIRTraversal {
  seq_num: number;
  fir_id: string;
  entry_time: string;
  exit_time: string;
  dwell_min: number;
}

export interface FlightFRADetailResponse {
  flight: {
    ectrl_id: number;
    period: string;
    adep: string;
    ades: string;
    ac_type: string;
    ac_operator: string;
    ac_reg: string;
    market_segment: string;
    requested_fl: number;
    max_actual_fl: number;
    fra_applicable: boolean;
    filed_off_block_time: string;
    actual_off_block_time: string;
    filed_arrival_time: string;
    actual_arrival_time: string;
    dep_delay_min: number;
    arr_delay_min: number;
  };
  planned: {
    distance_nm: number;
    air_time_min: number;
    max_fl: number;
    waypoint_count: number;
    total_fir_dwell_min: number;
    fir_sequence: FlightFIRTraversal[];
  };
  actual: {
    distance_nm: number;
    air_time_min: number;
    max_fl: number;
    waypoint_count: number;
    total_fir_dwell_min: number;
    fir_sequence: FlightFIRTraversal[];
  };
  fra_counterfactual: {
    realization_rate: number;
    cruise_tas_kts: number;
    gcd_nm: number;
    excess_vs_gcd_nm: number;
    fra_distance_saved_nm: number;
    fra_ideal_distance_nm: number;
    fra_time_saved_min: number;
    fra_ideal_air_time_min: number;
    fra_fuel_saved_kg: number;
    fra_co2_saved_kg: number;
    fra_cost_saved_eur: number;
  };
}
