# FlightML — TOC/TOD & Vertical Profile (CCO/CDO) Optimiser Frontend

An outward-facing, non-destructive web interface for diagnosing **vertical flight-profile inefficiencies** across **ECAC-to-ECAC** airspace: **step-climbs** (CCO interruptions), **cruise flight-level capping** (`KPI19`), **staircase descents / holding stacks** (CDO interruptions), and **per-FIR CCO/CDO attribution**.

This frontend (`frontend-vertical/`) is completely separate from FlightML's main `/cockpit` SPA (`frontend/`) and the FRA Stakeholder frontend (`frontend-fra/`), and is mounted at **`/toc-tod-optimiser/`** via [`flightml/api/routers/toc_tod_optimiser.py`](../flightml/api/routers/toc_tod_optimiser.py).

---

## 1. Interface & Capabilities

Designed as a **100vh non-scrolling bright-theme cockpit** for ANSPs, airlines, and airspace planners:

1. **Priority City-Pair Rankings (`ADEP → ADES`) ([`CityPairRankings.tsx`](src/components/CityPairRankings.tsx)):**
   - Ranks ECAC-to-ECAC city pairs by vertical + cruise excess fuel (`tonnes`), `CO₂` (`tonnes`), `€` value, mean cruise level capping (`FL_opt − FL_flown`), and CCO/CDO scores.
   - Supports **All Operations** vs. **Procedural Only (Excl. Weather)** filtering to isolate ATC-addressable inefficiencies from weather-impacted airport hours.
2. **FIR CCO/CDO & Level-Cap Scorecard ([`FIRVerticalScorecard.tsx`](src/components/FIRVerticalScorecard.tsx), [`FIREvolutionModal.tsx`](src/components/FIREvolutionModal.tsx)):**
   - Interactive Leaflet choropleth of ECAC FIRs/UIRs colored by **FIR Interruption Index (`0–100`)**.
   - **Hover any FIR row** in the table to highlight that FIR polygon on the map; **click any FIR** (table row or map polygon) to open its **12-month evolution modal** (`202411`–`202509`).
   - Breaks down `<FL245` level-off events by altitude band (`FL50–120`, `FL120–180`, `FL180–245`) and phase (`Climb` vs. `Descent`).
3. **3-Curve Vertical Situation Display (VSD) ([`VerticalProfileVSD.tsx`](src/components/VerticalProfileVSD.tsx)):**
   - Plots **Planned** (dashed blue), **Actual** (purple), and **Ideal CCO/CDO** (emerald green) profiles in **Flight Level (`FL`) vs. Cumulative Ground Distance (`NM`)**.
   - Marks the **`FL100` SID/STAR preservation floor** and red **`LEVEL_OFF`** points.
   - Includes a **Show on FIR Map** button to overlay the selected flight's Actual vs. Ideal 2D route and level-off coordinates directly on the FIR Scorecard map.
4. **Flight Drilldown & 6-Hour Weather Attribution ([`FlightDrilldownTable.tsx`](src/components/FlightDrilldownTable.tsx), [`FlightWeatherModal.tsx`](src/components/FlightWeatherModal.tsx)):**
   - Lists individual flights on the selected city pair with `Weather` vs. `Procedural` tags.
   - Clicking any **`Weather`** badge queries FlightML's historical ASOS/METAR engine (`MetarClient` + `analyze_delayed_flight_weather`) for both `ADEP` (off-block) and `ADES` (arrival), **plus a 6-hour prior METAR lookback timeline** to detect knock-on weather holding/metering even after conditions clear.
5. **Transparency Modals ([`VerticalAboutModal.tsx`](src/components/VerticalAboutModal.tsx), [`VerticalGlossaryModal.tsx`](src/components/VerticalGlossaryModal.tsx)):**
   - **About & Maths:** Full equations and two verifiable worked examples.
   - **Terms:** Searchable glossary + hover tooltips on every table column heading.

---

## 2. Data Transparency & Scoping

- **Strict Vertical-Only Scope (No Direct Routing):** Models economies strictly in climb (CCO), descent (CDO), airborne holding, and cruise level-capping (`FL_opt − FL_flown`). Horizontal direct routing and 4D speed compression are intentionally excluded (covered separately by the FRA Stakeholder frontend).
- **Strict ECAC-to-ECAC Scope:** Both city-pair aggregation and FIR spatial attribution enforce `ECAC_PREFIXES`, `is_ecac_airport`, and `is_ecac_fir` from [`fra_boundary_engine.py`](../flightml/geo/fra_boundary_engine.py), excluding intercontinental flights and oceanic FIRs (e.g., `EGGX`, `LPPO`, `ENOB`, `BGGL`).
- **Source Datasets:** Powered by FlightML's **ATC Digital Twin** outputs (`data/digital_twin/atc_twin_{period}.parquet` and `atc_twin_trajectories_{period}.parquet`) paired with empirical DDR2 `trajectory_actual`, `trajectory_planned`, and `flight_firs_actual`.
- **Pre-Aggregated Caches:** City-pair and FIR scorecards are cached in `.cache/analysis/vertical_optimiser/vertical_city_pairs_{period}.parquet` and `vertical_firs_{period}.parquet` (e.g., `202509`: `12,106` ECAC-to-ECAC city pairs and `71` ECAC FIRs).
- **Mandatory `<FL100` Preservation:** Ideal profiles preserve every waypoint below `FL100` verbatim so all reported savings respect real-world SID/STAR runway sequencing and noise abatement.

> **Data Confidentiality Notice:** Underlying Eurocontrol DDR2 trajectory archives are proprietary and are not redistributed in this repository.

---

## 3. Mathematical Specification

### 3.1 Pure Vertical Fuel, $\text{CO}_2$ & Economic Value
$$\text{Fuel Saved (kg)} = \text{CCO/CDO Waste} + \text{Actual} \times 0.65 \times \min(0.15,\ 0.00045 \cdot \text{Cap FL}) + \text{Hold}_{\text{min}} \times 36.0$$
$$\text{CO}_2\text{ Saved (kg)} = \text{Fuel Saved (kg)} \times 3.16 \qquad \text{Value (€)} = \text{Fuel Saved (kg)} \times 0.6421$$

### 3.2 Cruise Capping & City-Pair CCO / CDO Scores
$$\text{Cap FL} = \max(0, \text{FL}_{\text{opt}} - \text{FL}_{\text{flown}}), \qquad \text{Excess Ratio} = \frac{\max(0, \overline{\text{Actual Fuel}} - \overline{\text{Ideal Fuel}})}{\overline{\text{Actual Fuel}}}$$
$$\text{CCO Score (\%)} = \text{clip}\bigl(100 - 0.45 \cdot \overline{\text{Cap FL}} - 120 \cdot \text{Excess Ratio},\ 50,\ 99.5\bigr)$$
$$\text{CDO Score (\%)} = \text{clip}\bigl(100 - 4.5 \cdot \overline{\text{Hold min}} - 140 \cdot \text{Excess Ratio},\ 45,\ 99.5\bigr)$$

### 3.3 FIR Interruption Index (`0–100`)
Level-off points (`FL50`–`FL245` where $|\Delta \text{FL}| \le 1.0$) from a stratified 12,000-flight ECAC-to-ECAC sample are spatially joined to `FIREngine` polygons and combined with full-month cruise capping ($\text{FL}_{\text{opt}} - \text{FL}_{\text{flown}} \ge 20$):

$$\text{FIR Interruption Index} = \min\Biggl(100,\ 0.55 \cdot \frac{\text{LO}_{\text{FIR}}}{\max_{\text{FIR}}(\text{LO})} \cdot 100 + 0.45 \cdot \text{Cruise Cap Rate (\%)}\Biggr)$$

---

## 4. Running, Building & Testing

### Start Backend + Built Frontend
```powershell
python -m uvicorn flightml.api.app:app --reload --port 8000
```
Open **`http://localhost:8000/toc-tod-optimiser/`**.

### Frontend Development & Production Build
```powershell
cd frontend-vertical
npm install
npm run dev      # Hot-reload dev server on port 5175
npm run build    # Type-checks (tsc -b) and builds to dist/
```

### API & Mathematical Stress Tests
```powershell
pytest tests/test_toc_tod_optimiser.py tests/test_toc_tod_optimiser_math_stress.py -v
```
