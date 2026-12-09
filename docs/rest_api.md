# REST API Reference 🌐

FlightML includes an asynchronous **FastAPI** web service providing REST endpoints for aeronautical data queries, $5^\circ \times 5^\circ$ airspace saturation, 4D trajectory analytics, ICAO GANP & Eurocontrol PRU KPIs, Eurocontrol CRCO route charges (`€ EUR`), and prescriptive operations research.

---

> [!IMPORTANT]
> ### 🔒 Synthetic Example Outputs Policy
> All sample JSON responses, flight identifiers (e.g., `900104215`), and aircraft tail registrations (e.g., `G-SYNA`, `EI-SYNB`) shown below are realistic synthetic records generated to illustrate API schemas without exposing proprietary archive rows. All monetary fields are reported in **Euros (`€`, `EUR`)**.

---

## 🚀 Starting the API Service

```bash
flightml serve --host 127.0.0.1 --port 8000
```

- **Base URL**: `http://localhost:8000/api/v1`
- **Interactive Swagger UI**: `http://localhost:8000/docs`
- **Redoc UI**: `http://localhost:8000/redoc`

---

## 📑 Endpoints Catalog

### 1. System, Discovery & Search

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service health status and link to `/docs`. |
| `GET` | `/api/v1/periods` | List all ingested Eurocontrol periods (e.g. `202510`, `202410`). |
| `GET` | `/api/v1/summary` | Global dataset statistics (total flights, operators, airports, delays). |
| `GET` | `/api/v1/flights/search` | Multi-criteria flight search with human-readable labels. |
| `GET` | `/api/v1/flights/{ectrl_id}` | Retrieve flight metadata, filed vs. actual route, and 4D holding summary. |
| `GET` | `/api/v1/flights/{ectrl_id}/map` | Render interactive HTML Leaflet map of 4D trajectory and holding stacks. |

---

### 2. Airspace Saturation, AUA Dwell & 4D Conflict Detection

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/airspace/grid-saturation` | Period-average hourly flight density & Dynamic Complexity Index per $5^\circ \times 5^\circ$ square (`hour=0..23`). |
| `GET` | `/api/v1/airspace/conflicts` | 1-minute interpolated 4D co-altitude proximity scanner (`< 5 nm` / `< 1,000 ft`) and sector complexity. |
| `GET` | `/api/v1/fir/saturation` | Hourly traffic saturation across European Flight Information Regions (`FIRs`). |
| `GET` | `/api/v1/flights/{ectrl_id}/fir-dwell` | Single-flight FIR entry/exit dwell efficiency vs. filed flight plan. |
| `GET` | `/api/v1/aua/saturation` | Hourly saturation across granular ATC Unit Airspaces (`TMA`, `CTA`, `UTA`). |
| `GET` | `/api/v1/flights/{ectrl_id}/aua-dwell` | Single-flight terminal (`TMA`) vs. en-route (`CTA`/`UTA`) dwell breakdown. |
| `GET` | `/api/v1/airports/{ident}/radio-workload` | Estimate ATC controller-pilot VHF voice frequency occupancy (`%`). |

#### Synthetic Example: `GET /api/v1/airspace/grid-saturation?hour=10&period=202510`
```json
{
  "period": "202510",
  "hour_utc": 10,
  "total_active_squares": 65,
  "critical_squares_count": 9,
  "high_density_squares_count": 14,
  "max_avg_flights_per_hour": 312.4,
  "squares": [
    {
      "cell_lat": 45,
      "cell_lon": 5,
      "cell_label": "45°N to 50°N, 5°E to 10°E",
      "active_days": 31,
      "avg_flights_per_hour": 312.4,
      "peak_flights_per_hour": 368,
      "vertical_transition_pct": 34.2,
      "avg_flight_level": 330.0,
      "dynamic_complexity_score": 472.7,
      "saturation_status": "CRITICAL_SATURATION"
    }
  ]
}
```

---

### 3. ICAO GANP & Eurocontrol PRU KPIs, CDO/CCO & Free Route Airspace (`FRA`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/kpis/multi-level` | Multi-tier KPI suite across Flight, Fleet, Airport, and Network levels with timeframe filtering (`start_date`, `end_date`, `operator`, `airport`). |
| `GET` | `/api/v1/flights/{ectrl_id}/pru-kpis` | Compute `KPI04 KEP`, `KPI05 KEA`, `KPI08 ASMA`, and `KPI19` level-capping scorecard. |
| `GET` | `/api/v1/flights/{ectrl_id}/cdo` | Continuous Descent Operations (`KPI19 CDO`) compliance and level-off events. |
| `GET` | `/api/v1/flights/{ectrl_id}/cco` | Continuous Climb Operations (`KPI17 CCO`) compliance and climb level-offs. |
| `GET` | `/api/v1/flights/{ectrl_id}/vertical-profile` | Unified 3-phase vertical efficiency report (`CCO` + `Cruise Cap` + `CDO`). |
| `GET` | `/api/v1/pru/level-capping` | Top corridors affected by systematic `KPI19` cruise flight-level capping. |
| `GET` | `/api/v1/flights/{ectrl_id}/fra` | Snap 4D waypoints to ATS airways and 5-letter fixes to compute `FRA` directness. |
| `GET` | `/api/v1/fra/evolution` | Compare Free Route Airspace (`FRA`) directness shift across two archives. |

---

### 4. Fuel Burn, LTO Surface Emissions, Contrails & Eurocontrol CRCO (`€ EUR`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/fuel/prices` | Historical weekly Jet-A spot prices in Euros (`price_eur_per_gallon`, `price_eur_per_kg`). |
| `GET` | `/api/v1/flights/{ectrl_id}/fuel` | OpenAP excess fuel burn, $\text{CO}_2$, and weekly spot cost in Euros (`€`). Supports `engine_override` query parameter to evaluate specific engine variant efficiencies. |
| `GET` | `/api/v1/surface/taxi-out` | Airport `KPI02 ATOT` queue delays and ICAO EDB v32B LTO idle emissions. |
| `GET` | `/api/v1/flights/{ectrl_id}/taxi-out` | Single-flight surface taxi-out `ATOT` delay and 7% idle $\text{NO}_x / \text{CO} / \text{nvPM}$ emissions. |
| `GET` | `/api/v1/flights/{ectrl_id}/crco-cost` | Eurocontrol CRCO Service Units (`SU`), FIR fees (`€`), and Total Direct Operating Cost (`€`). |
| `GET` | `/api/v1/economics/route-avoidance` | Corridor CRCO Route-Charge vs. Extra Fuel Burn economic trade-off analysis (`€`). |
| `GET` | `/api/v1/flights/{ectrl_id}/contrails` | Upper-air wind optimality (`TAS` vs `GS`), Equivalent Still Air Distance (`esad_nm`), wind routing verdict, and persistent contrail `ISSR` forcing (`CO₂e`). |

#### Synthetic Example: `GET /api/v1/flights/900104215/fuel?period=202510`
```json
{
  "ectrl_id": 900104215,
  "ac_type": "B77W",
  "optimal_cruise_fl": 340.0,
  "requested_fl": 320.0,
  "actual_cruise_fl": 320.0,
  "excess_distance_nm": 24.0,
  "holding_duration_min": 4.5,
  "holding_fuel_kg": 315.0,
  "detour_fuel_kg": 288.0,
  "excess_altitude_fuel_kg": 412.5,
  "total_excess_fuel_kg": 1015.5,
  "excess_co2_kg": 3208.98,
  "fuel_price_eur_per_gallon": 1.954,
  "fuel_price_eur_per_kg": 0.6421,
  "fuel_price_week": "2025-W40 (2025-09-29 to 2025-10-05)",
  "estimated_excess_fuel_cost_eur": 652.05
}
```

---

### 5. Diagnostics, Safety & Prescriptive Operations Research

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/flights/{ectrl_id}/diagnostics` | Multi-factor delay root-cause attribution (tail rotation, holding, crosswinds, ceiling). |
| `GET` | `/api/v1/flights/{ectrl_id}/runway-safety` | Arrival runway braking action, density altitude, and stopping distance margin (`LDA`). |
| `GET` | `/api/v1/sim/tail-swaps` | Prescriptive hub tail-swap recovery optimizer (`Tail A ⇄ Tail B`, `€ EUR` savings). |
| `GET` | `/api/v1/stress-test` | Multi-shock airline fleet delay contagion and fragility threshold analysis. |
| `GET` | `/api/v1/twins/compare` | Benchmark most vs. least efficient twin flights on the same city pair and aircraft type. |
| `GET` | `/api/v1/periods/compare` | Macro traffic growth, delay drift, and fleet modernization across archives. |
| `GET` | `/api/v1/airac/diff` | Diff airway segments and FIR boundaries across contiguous AIRAC cycles. |

---

### 6. Longitudinal Trends, Airspace Forecasting, Behavioral Economics & Delay Contagion (`/api/v3`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v3/longitudinal/timeline` | Multi-period historical metrics and fleet modernization trends across archives (`cohort=yoy|all`). |
| `GET` | `/api/v3/longitudinal/compare` | Controlled Year-over-Year (YoY) delta benchmarking between matched seasonal archives. |
| `GET` | `/api/v3/longitudinal/seasonality` | 3-season annual network decomposition (Winter Trough, Summer Peak, Autumn Shoulder) and elasticity. |
| `GET`/`POST` | `/api/v3/predict/airspace` | Forward airspace sector capacity breach and variable-resolution spatial density hotspot forecasting. |
| `GET` | `/api/v3/economics/flight-doc/{ectrl_id}` | Disaggregated Direct Operating Cost ($\text{DOC} = \text{Fuel } € + \text{Time/Crew } € + \text{CRCO Charges } €$). |
| `GET` | `/api/v3/economics/avoidance-corridors` | Systematic network scanner for CRCO route charge avoidance detour corridors. |
| `GET`/`POST` | `/api/v3/economics/simulate-harmonization` | Single European Sky (SES) unified European en-route flat-rate policy counterfactual simulation. |
| `GET` | `/api/v3/delay/spreaders` | Airframe rotation delay super-spreader detection on a specific operating date. |
| `GET` | `/api/v3/delay/repeat-offenders/routes` | Period-wide scan for chronic repeat offender city-pair routes triggering downstream delay spirals. |
| `GET` | `/api/v3/delay/repeat-offenders/operators` | Period-wide carrier-level delay contagion metrics, infection multipliers, and reactionary costs (`€`). |
| `GET`/`POST` | `/api/v3/sim/network-shock` | Systemic network disruption and delay propagation simulator for airport runway and FIR capacity cuts. |

#### Synthetic Example: `GET /api/v3/longitudinal/compare?baseline=202410&target=202510`
```json
{
  "period_baseline": "202410",
  "period_target": "202510",
  "season_label": "Autumn Shoulder",
  "is_matched_season": true,
  "year_gap": 1,
  "total_flights_baseline": 891648,
  "total_flights_target": 934141,
  "total_flights_delta": 42493,
  "total_flights_growth_pct": 4.77,
  "daily_flights_baseline": 28762.8,
  "daily_flights_target": 30133.6,
  "daily_flights_growth_pct": 4.77,
  "avg_arr_delay_baseline_min": 5.18,
  "avg_arr_delay_target_min": 5.74,
  "arr_delay_delta_min": 0.56,
  "otp_15_baseline_pct": 83.9,
  "otp_15_target_pct": 82.1,
  "otp_15_delta_pct": -1.8,
  "newgen_share_baseline_pct": 24.64,
  "newgen_share_target_pct": 28.17,
  "newgen_share_delta_pct": 3.53
}
```

#### Synthetic Example: `GET /api/v3/economics/flight-doc/900104215?period=202510`
```json
{
  "ectrl_id": 900104215,
  "period": "202510",
  "route": "EGLL ➔ LIRF",
  "ac_type": "A320",
  "ac_operator": "SYN",
  "distance_nm": 780.4,
  "flight_duration_min": 122.5,
  "fuel_burn_kg": 4620.0,
  "fuel_cost_eur": 2966.50,
  "time_crew_cost_eur": 1732.50,
  "crco_navigation_charges_eur": 1584.20,
  "total_doc_eur": 6283.20,
  "fuel_cost_share_pct": 47.2,
  "time_cost_share_pct": 27.6,
  "crco_cost_share_pct": 25.2,
  "avoidance_incentive_ratio": 1.84
}
```

#### Synthetic Example: `GET /api/v3/delay/repeat-offenders/routes?period=202510&top_n=2`
```json
{
  "period": "202510",
  "thresholds": {
    "min_primary_delay_min": 25.0,
    "min_propagated_delay_min": 10.0,
    "min_incidents": 3
  },
  "repeat_offender_routes": [
    {
      "route": "EIDW ➔ EHAM",
      "incident_count": 36,
      "avg_primary_dep_delay_min": 48.6,
      "total_downstream_legs_infected": 68,
      "total_reactionary_delay_hours": 27.1,
      "total_reactionary_cost_eur": 170625.0,
      "top_operators": ["SYN", "EZY"]
    },
    {
      "route": "EDDB ➔ LEPA",
      "incident_count": 20,
      "avg_primary_dep_delay_min": 57.5,
      "total_downstream_legs_infected": 34,
      "total_reactionary_delay_hours": 10.6,
      "total_reactionary_cost_eur": 66780.0,
      "top_operators": ["SYN"]
    }
  ]
}
```

---

## 9. Passenger Travel Copilot & Public Travel Risk

### `GET /api/v1/passenger/itinerary-risk`
Assess multi-leg flight journey delay risk, transfer hub missed connection probability, live 7-day meteorological forecast impact, EU261/UK261 statutory passenger rights, and full diagnostic data provenance.

#### Query Parameters
- `origin` *(string, default: "EINN")*: 4-letter ICAO code of departure airport.
- `destination` *(string, default: "EBBR")*: 4-letter ICAO code of arrival airport.
- `hub` *(string, optional, default: null)*: 4-letter ICAO code of transfer connection hub (leave empty for direct flights).
- `day_of_week` *(string, default: "tuesday")*: Day of the week.
- `time_window` *(string, default: "morning")*: Departure wave (`morning`, `midday`, `afternoon`, `evening`).
- `scheduled_layover_min` *(integer, default: 75)*: Scheduled connection layover duration at transfer hub in minutes.
- `date` *(string, optional)*: Target flight date `YYYY-MM-DD` or relative keywords (`today`, `tomorrow`, `next tuesday`).
- `period` *(string, default: "auto")*: Eurocontrol baseline data period (defaults to `auto` for intelligent seasonal and modern archive selection).
- `debug` *(boolean, default: false)*: Set to `true` to return full `debug_audit` dictionary including DuckDB SQL queries, sample historical records, NWP endpoints, and MCT buffer calculations.

#### Response Schema
```json
{
  "itinerary_id": "EINN_EGLL_EBBR_Tue_2026-11-17_P202510",
  "origin": "EINN",
  "hub": "EGLL",
  "destination": "EBBR",
  "day_of_week": "Tuesday",
  "time_window": "Morning",
  "target_date": "2026-11-17",
  "period": "202510",
  "period_selection_reason": "Closest seasonal match (autumn shoulder season: October 2025, archive 202510) for flight date 2026-11-17.",
  "overall_delay_risk_score": 63.6,
  "overall_delay_risk_level": "ELEVATED",
  "legs": [
    {
      "origin": "EINN",
      "destination": "EGLL",
      "dominant_operator": "EIN",
      "operator_name": "Aer Lingus (operated as BAW codeshare)",
      "typical_aircraft": "A20N",
      "mean_arr_delay_min": 5.8,
      "median_arr_delay_min": 1.0,
      "p90_arr_delay_min": 32.2,
      "prob_delay_gt_15m_pct": 22.5,
      "weather_risk_multiplier": 1.15,
      "weather_adjusted_prob_delay_pct": 25.8
    }
  ],
  "connection": {
    "hub": "EGLL",
    "hub_name": "London Heathrow Airport",
    "scheduled_layover_min": 75,
    "minimum_connection_time_min": 90,
    "effective_mct_min": 91.0,
    "effective_slack_buffer_min": -19.0,
    "slack_buffer_min": -15.0,
    "misconnect_probability_pct": 99.0,
    "luggage_transfer_risk_pct": 78.0,
    "luggage_status": "CRITICAL_RISK_CARRY_ON_ADVISED",
    "misconnect_risk_level": "CRITICAL"
  },
  "passenger_rights": {
    "statutory_framework": "EU Regulation 261/2004 & UK261 Statutory Passenger Charter",
    "total_journey_distance_km": 942.0,
    "compensation_bracket": "Short-haul (≤ 1,500 km)",
    "statutory_compensation_amount_eur": 250.0,
    "delay_threshold_hours": 3.0,
    "right_to_care_hours": 2.0
  },
  "debug_audit": {
    "period_selection": {
      "winning_period": "202510",
      "candidates": [
        {"period": "202510", "total_score": 11, "is_winner": true}
      ]
    },
    "legs_audit": [
      {
        "origin": "EINN",
        "destination": "EGLL",
        "query_executed": "SELECT ... FROM flights WHERE adep = 'EINN' AND ades = 'EGLL'",
        "sample_records": [
          {"ectrl_id": 291268739, "operator": "EIN", "aircraft_type": "A21N", "arr_delay_min": 19.0}
        ]
      }
    ],
    "weather_audit": [
      {
        "airport": "EINN",
        "api_endpoint": "https://api.open-meteo.com/v1/forecast (ECMWF / DWD ICON Ensemble)",
        "is_live_api": true,
        "temperature_c": 9.9,
        "wind_speed_kts": 10.3
      }
    ]
  }
}
```

---

## 10. Standalone Stakeholder Dashboard Endpoints

For interactive web SPAs and programmatic parameter tuning, see [Standalone Stakeholder Dashboards](stakeholder_dashboards.md):

- **FRA Stakeholder Dashboard (`/api/v1/fra-dashboard`)**: `/overview`, `/firs`, `/countries`, `/boundaries`, `/boundaries/geometry`, `/boundaries/{pair_id}/monthly`, `/boundaries/{pair_id}/forecast`, `/firs/{fir_id}/geometry`, `/flights`, `/flights/{period}/{ectrl_id}`. Supports optional in-session formula overrides (`realization_rate`, `cruise_tas_kts`, `kg_fuel_per_nm`, `co2_per_kg_fuel`, `jet_a_eur_per_kg`, `saf_lifecycle_reduction`).
- **TOC/TOD Vertical Optimiser (`/api/v1/vertical-optimiser`)**: `/periods`, `/city-pairs`, `/firs`, `/firs/geometry`, `/firs/{fir_id}/evolution`, `/city-pairs/{adep}/{ades}/flights`, `/flights/{ectrl_id}/vsd`, `/flights/{ectrl_id}/weather`. Supports optional in-session formula overrides (`level_off_fuel_kg`, `hold_fuel_kg_per_min`, `cruise_burn_share`, `cap_penalty_per_fl`, `max_cap_penalty`, `co2_per_kg_fuel`, `jet_a_eur_per_kg`, `interruption_lvl_weight`, `interruption_cap_weight`).


