# Standalone Stakeholder Dashboards (FRA & TOC/TOD Vertical Optimiser)

FlightML includes two standalone, non-scrolling React + TypeScript + FastAPI stakeholder web applications mounted directly alongside the core REST API without modifying the Streamlit workbench or core simulation modules.

---

## Launching Both Dashboards

Build each frontend once (if `dist/` is not yet present) and start the FastAPI server:

```bash
# Build FRA Stakeholder Dashboard
cd frontend-fra && npm install && npm run build && cd ..

# Build TOC/TOD Vertical Optimiser
cd frontend-vertical && npm install && npm run build && cd ..

# Start FastAPI (serves both SPAs + REST APIs)
python -m uvicorn flightml.api.app:app --reload --port 8000
```

- **FRA Boundary Stakeholder Dashboard**: `http://localhost:8000/fra-dashboard`
- **TOC/TOD & Vertical Profile (CCO/CDO) Optimiser**: `http://localhost:8000/toc-tod-optimiser`

---

## 1. FRA Boundary Stakeholder Dashboard (`/fra-dashboard`)

Full documentation: [frontend-fra/README.md](../frontend-fra/README.md)

### Key Capabilities
- **12-Month Empirical Baseline (`202411`–`202510`)**: Scaled month-by-month to official Eurocontrol network totals, focusing on **SESAR CP1 AF3 upper airspace (`FL305+`)**.
- **Unified Country / UAC & FIR Filtering**: Aggregate all FIRs belonging to a state—including multinational **Maastricht UAC (`MUAC`)**—or isolate individual FIRs and shared FIR–FIR boundary gateways.
- **Color-Coded Boundary Gateway Map**: Leaflet map styling actual shared boundary segments by **FRA-BPI** priority (`Effectively FRA`, `Moderate Priority`, `High Priority`, `Prime Bottleneck`).
- **Seasonality & 20-Year SAF Forecaster**: 12-month empirical seasonality paired with a 1–20 year horizon model incorporating EU ReFuelEU Aviation SAF mandates and 4 fuel price escalation regimes.
- **FL305+ Flight Drilldown & All-ECAC Report**: Inspect individual planned vs. actual vs. FRA counterfactual flights on any day (`2024-11-01` to `2025-10-31`) or export an All-ECAC executive summary.
- **Interactive Tune Formulae Modal**: Inspect live equations (`Detour Saved`, `Time Saved`, `Fuel Saved`, `CO₂ Mitigated`, `Cost Saved`, `Net CO₂ w/ SAF`) and temporarily override `realization_rate`, `cruise_tas_kts`, `kg_fuel_per_nm`, `co2_per_kg_fuel`, `jet_a_eur_per_kg`, `traffic_growth_pct`, and `saf_lifecycle_reduction` in-session without altering cached Parquet files.

### API Prefix: `/api/v1/fra-dashboard`
- `GET /overview`, `/firs`, `/countries`, `/boundaries`, `/boundaries/geometry`
- `GET /boundaries/{pair_id}/monthly`, `/boundaries/{pair_id}/forecast`
- `GET /firs/{fir_id}/geometry`, `/flights`, `/flights/{period}/{ectrl_id}`

---

## 2. TOC/TOD & Vertical Profile (CCO/CDO) Optimiser (`/toc-tod-optimiser`)

Full documentation: [frontend-vertical/README.md](../frontend-vertical/README.md)

### Key Capabilities
- **ECAC-to-ECAC Commercial Fixed-Wing Scope**: Evaluates 100% of ECAC-to-ECAC commercial fixed-wing flights (`>= FL100`, excluding rotorcraft and capping turboprop optimal cruise FL at `<= FL250`) while strictly preserving `< FL100` SID/STAR procedures.
- **Vertical-Only Economics**: Quantifies climb/descent level-off waste (`< FL245`), cruise level-capping fuel penalties (`FL_opt - true_flown_FL`), and holding stack burn—excluding horizontal direct routing.
- **City-Pair Rankings & FIR Scorecard**: Interactive city-pair leaderboard (with airport filter) and spatial FIR CCO/CDO interruption scorecard with 12-month longitudinal evolution modals.
- **3-Curve Vertical Situation Display (VSD)**: Planned vs. Actual vs. Ideal altitude-vs-distance profiles, climb/descent level-off markers, and flight-path overlay on the FIR scorecard map.
- **Two-Stage Synoptic METAR Weather Verification**: Cross-references operational weather delay flags against harvested IEM ASOS/METAR observations (`data/weather_repo/synoptic_metars.parquet`) with 6-hour lookback, distinguishing `confirmed_weather` from `unconfirmed_delay` (benign/VFR delay clusters addressable by ATC). Populate or resume weather archives via:
  ```bash
  python scripts/harvest_weather_metars.py --execute --delay 2.5 --checkpoint-every 1
  ```
- **Interactive Tune Formulae Modal**: Inspect vertical waste equations and temporarily override `level_off_fuel_kg`, `hold_fuel_kg_per_min`, `cruise_burn_share`, `cap_penalty_per_fl`, `max_cap_penalty`, `co2_per_kg_fuel`, `jet_a_eur_per_kg`, `interruption_lvl_weight`, and `interruption_cap_weight` in-session.

### API Prefix: `/api/v1/vertical-optimiser`
- `GET /periods`, `/city-pairs`, `/firs`, `/firs/geometry`, `/firs/{fir_id}/evolution`
- `GET /city-pairs/{adep}/{ades}/flights`, `/flights/{ectrl_id}/vsd`, `/flights/{ectrl_id}/weather`
