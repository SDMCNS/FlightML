# FlightML — FRA Stakeholder Value-Add Assessment Frontend

A web application for evaluating **Cross-Border Free Route Airspace (FRA)** performance, capacity bottlenecks, and multi-horizon economic & decarbonization value across **ECAC upper airspace (`FL305+`)**, supporting **SESAR Common Project 1 (CP1 AF3, Regulation (EU) 2021/116)**.

This frontend (`frontend-fra/`) is completely decoupled from FlightML's main `/cockpit` SPA (`frontend/`) and is served at **`/fra-dashboard/`** via an isolated FastAPI router ([`flightml/api/routers/fra_stakeholder.py`](../flightml/api/routers/fra_stakeholder.py)).

---

## 1. Interface & Capabilities Overview

The dashboard is structured as a **100vh non-scrolling desktop cockpit** designed for ANSPs, SESAR Deployment Manager (SDM) stakeholders, airlines, and airspace regulators:

### Global Controls (Header)
- **Country / UAC Focus:** Select any European State (aggregating all FIRs/UIRs in that country into a single border-deduplicated calculation alongside a per-FIR breakdown chip bar) or **`Maastricht UAC (MUAC)`** (spanning `EBURUIR`, `EHAAFIR`, and `EDVVUIR` across Belgium, Luxembourg, the Netherlands, and NW Germany).
- **FIR Focus:** Isolate any individual FIR or UIR (e.g., `LFFFUIR`, `EDUUUIR`, `EGTTUIR`).
- **Counterfactual Mode:** Toggle between **Operational FRA (`R = 85%`)** (accounting for weather avoidance, military Special Use Airspace, and tactical ATC separation) and **Pure Idealised FRA (`R = 100%`)**.
- **Cruise TAS (`kts`):** Configurable True Airspeed (default `450 kts`) used to convert avoided lateral detour distance (`NM`) into aircraft block/air time saved (`hours` and `min/flight`).

### Main Views
1. **FIR Gateway & Shared Boundary Map ([`FIRBoundaryMap.tsx`](src/components/FIRBoundaryMap.tsx)):**
   - Renders actual Shapely-extracted shared FIR/UIR border lines (`LineString` / `MultiLineString`) over OpenStreetMap tiles, color-coded by FRA status:
     - **Red:** Prime Bottleneck Gateway (highest priority for cross-border FRA harmonization)
     - **Amber:** Medium Priority Gateway
     - **Green:** Effectively Cross-Border FRA Gateway
     - **Cyan:** Currently Selected Gateway
2. **Empirical Baseline vs. Counterfactual FRA Ranking ([`BoundaryComparison.tsx`](src/components/BoundaryComparison.tsx)):**
   - Compares the 12-month empirical baseline against Pure FRA (`100%`) and Operational FRA (`85%`), highlighting the weather/SUA operational gap.
   - Sortable and filterable table ranked by **FRA-BPI** (Boundary Priority Index, 0–100), crossings, mean detour (`NM`), time saved, and annual value (`€`).
3. **12-Month Seasonality & 1/5/20-Year Forecaster ([`SeasonalityChart.tsx`](src/components/SeasonalityChart.tsx), [`HorizonForecaster.tsx`](src/components/HorizonForecaster.tsx)):**
   - **Seasonality:** Month-by-month empirical profile from `202411` to `202510` (Winter trough vs. Summer peak) across `€` Value, Aircraft-Hours, and Crossings.
   - **Multi-Horizon Forecaster:** Interactive sliders for FRA Realization Rate (`50%–100%`), Annual Traffic Growth (`0%–5%/yr`), and Jet-A fuel price regimes (`Constant`, `+1.5%/yr`, `+3.5%/yr`, `+6.5%/yr`), incorporating **EU ReFuelEU Aviation** SAF blending mandates (`2%` in 2025 $\rightarrow$ `42%` in 2045).

### Stakeholder Modals
- **Inspect Flights (`FL305+`) ([`FlightDrilldownModal.tsx`](src/components/FlightDrilldownModal.tsx)):** Select any day (`2024-11-01` to `2025-10-31`), applicable FIR↔FIR boundary, and optional `ADEP` / `ADES` ICAO codes to inspect individual empirical flights operating above `FL305`, comparing **Planned (Filed)** vs. **Actual (Flown)** vs. **FRA Counterfactual** metrics and FIR traversal sequences.
- **All ECAC Report ([`SummaryReportModal.tsx`](src/components/SummaryReportModal.tsx)):** Generates a network-wide All-ECAC executive briefing using current parameters with 1-click **Print / PDF**, **Export `.MD`**, **Copy Markdown**, and **Export `.CSV`**.
- **About & Maths ([`AboutModal.tsx`](src/components/AboutModal.tsx)):** Displays the exact equations and two verifiable worked arithmetic examples.
- **Terms ([`GlossaryModal.tsx`](src/components/GlossaryModal.tsx)):** Searchable glossary of SESAR, airspace, trajectory, and economic terms.

---

## 2. Data Transparency & Empirical Baseline

All aggregated metrics are derived from **12 contiguous months (`202411`–`202510`)** of Eurocontrol DDR2 flight-plan and radar-trajectory archives, pre-aggregated into `.cache/analysis/fra_dashboard_202411_202510.parquet` (`2,257` boundary-month records) for sub-50 ms API responses.

| Metric | 12-Month Total (`202411`–`202510`) |
| :--- | :---: |
| **Empirical DDR2 Flights Processed** | **10,235,149 flights** |
| **Official Eurocontrol Network Flights (Reconciled)** | **11,061,273 flights** |
| **Raw Cross-Border FIR Crossings** | **29,897,302 crossings** |
| **Network-Scaled Cross-Border FIR Crossings** | **32,303,933 crossings** |

### Monthly Reconciliation Schedule

| Archive Period | DDR2 Archive Flights | Official Eurocontrol Network Flights |
| :--- | :---: | :---: |
| `202411` (Nov 2024) | 714,083 | 779,106 |
| `202412` (Dec 2024) | 732,074 | 795,239 |
| `202501` (Jan 2025) | 691,278 | 745,085 |
| `202502` (Feb 2025) | 656,458 | 713,160 |
| `202503` (Mar 2025) | 759,566 | 825,871 |
| `202504` (Apr 2025) | 848,673 | 918,900 |
| `202505` (May 2025) | 926,106 | 1,000,184 |
| `202506` (Jun 2025) | 957,457 | 1,037,280 |
| `202507` (Jul 2025) | 1,019,405 | 1,097,183 |
| `202508` (Aug 2025) | 1,027,054 | 1,097,059 |
| `202509` (Sep 2025) | 968,854 | 1,044,210 |
| `202510` (Oct 2025) | 934,141 | 1,007,996 |

> **Data Confidentiality Notice:** Underlying Eurocontrol DDR2 trajectory and flight-plan archives are proprietary and are neither bundled nor redistributed in this repository. The dashboard serves aggregated boundary KPIs, GeoJSON geometries, and local-session drilldowns from the user's own licensed FlightML DuckDB/Parquet store.

---

## 3. Mathematical Specification

### 3.1 Lateral Detour, Directness & Realization Factor ($R$)
For each FIR↔FIR boundary pair with network-scaled crossings $N$ and empirical mean lateral detour $\overline{d}_{\text{NM}}$:

$$\text{Directness Index (\%)} = \frac{\text{GCD}_{\text{NM}}}{\text{Actual Distance}_{\text{NM}}} \times 100$$

$$\text{Detour Saved}_{\text{NM}} = N \times \overline{d}_{\text{NM}} \times R$$

- **$R = 1.00$ (Pure Idealised FRA):** Theoretical ceiling removing 100% of measured boundary dog-legs.
- **$R = 0.85$ (Operational FRA):** Default realistic operational target, reserving 15% for convective weather avoidance, active military Special Use Airspace (SUA), and tactical ATC separation.

### 3.2 Aircraft Block / Air Time Saved (Cruise TAS Conversion)
Radar detours are measured in nautical miles ($\text{NM}$). Using the user-selected **Cruise True Airspeed** ($\text{TAS}$, default $450\text{ kts}$):

$$\text{Time Saved (min/flight)} = \frac{\overline{d}_{\text{NM}} \times R}{\text{TAS}} \times 60$$

$$\text{Total Aircraft-Hours Saved} = \frac{N \times \text{Time Saved (min/flight)}}{60} = \frac{\text{Detour Saved}_{\text{NM}}}{\text{TAS}}$$

### 3.3 Fuel Burn, $\text{CO}_2$ Emissions & Economic Value
Using Eurocontrol standard narrowbody cruise burn ($3.20\text{ kg/NM}$), the ICAO/IPCC Jet-A emission factor ($3.16\text{ kg CO}_2/\text{kg fuel}$), and the Eurocontrol Jet-A fuel price benchmark ($€0.6421/\text{kg}$):

$$\text{Fuel Saved (tonnes)} = \frac{\text{Detour Saved}_{\text{NM}} \times 3.20}{1000}$$

$$\text{Gross CO}_2\text{ Mitigated (tonnes)} = \text{Fuel Saved (tonnes)} \times 3.16$$

$$\text{Economic Fuel Value (€)} = \text{Fuel Saved (tonnes)} \times 1000 \times 0.6421$$

### 3.4 Multi-Horizon & ReFuelEU Aviation SAF Lifecycle Model
For forecast year $y \in \{1,\dots,20\}$ with annual traffic growth rate $g$ and annual fuel price escalation $e$:
- **Traffic & Fuel Escalation:** Annual volume scales by $(1 + g)^{y-1}$; annual fuel cost savings scale by $(1 + g)^{y-1}(1 + e)^{y-1}$ across four regimes: `Constant (0%)`, `Optimistic (+1.5%/yr)`, `Median (+3.5%/yr)`, and `Shock (+6.5%/yr)`.
- **ReFuelEU SAF Blending Schedule (Regulation (EU) 2023/2405):** Minimum SAF share $s(y)$ linearly interpolates milestones: `2%` (Year 1 / 2025) $\rightarrow$ `6%` (Year 5 / 2030) $\rightarrow$ `20%` (Year 10 / 2035) $\rightarrow$ `34%` (Year 15 / 2040) $\rightarrow$ `42%` (Year 20 / 2045).
- **Net Lifecycle $\text{CO}_2$:** Assuming an $80\%$ lifecycle carbon reduction on the SAF share:

$$\text{CO}_{2,\text{net}}(y) = \text{CO}_{2,\text{gross}}(y) \times \bigl(1 - 0.80 \cdot s(y)\bigr)$$

### 3.5 Single-Flight `FL305+` Counterfactual
Per CP1 AF3, upper-airspace FRA applies to flights reaching at least **`FL305`**. For a single flight with flown distance $D_{\text{actual}}$ and airport-to-airport Great-Circle Distance $D_{\text{GCD}}$:

$$\text{Excess}_{\text{NM}} = \max(0, D_{\text{actual}} - D_{\text{GCD}}), \qquad \text{Saved}_{\text{NM}} = \text{Excess}_{\text{NM}} \times R$$

---

## 4. Architecture & Endpoints

- **Frontend:** `frontend-fra/` (React 19, TypeScript, Vite 8, Leaflet 1.9, Lucide icons), built to `frontend-fra/dist/` and mounted at `/fra-dashboard`.
- **Backend Router:** [`flightml/api/routers/fra_stakeholder.py`](../flightml/api/routers/fra_stakeholder.py) mounted in [`flightml/api/app.py`](../flightml/api/app.py):
  - `GET /api/v1/fra-dashboard/overview`
  - `GET /api/v1/fra-dashboard/countries`
  - `GET /api/v1/fra-dashboard/firs`
  - `GET /api/v1/fra-dashboard/boundaries`
  - `GET /api/v1/fra-dashboard/boundaries/geometry`
  - `GET /api/v1/fra-dashboard/boundaries/{pair_id}/monthly`
  - `GET /api/v1/fra-dashboard/boundaries/{pair_id}/forecast`
  - `GET /api/v1/fra-dashboard/firs/{fir_id}/geometry`
  - `GET /api/v1/fra-dashboard/flights`
  - `GET /api/v1/fra-dashboard/flights/{period}/{ectrl_id}`

---

## 5. Running, Building & Stress Testing

### Start the Backend + Built Dashboard
From the repository root (`FlightML/`):

```powershell
python -m uvicorn flightml.api.app:app --reload --port 8000
```

Open **`http://localhost:8000/fra-dashboard/`**.

### Frontend Development & Production Build
```powershell
cd frontend-fra
npm install
npm run dev      # Hot-reload dev server on port 5174 (proxies API calls to :8000)
npm run build    # Type-checks (tsc -b) and builds production bundle to dist/
```

### Mathematical Stress & API Verification
```powershell
pytest tests/test_fra_stakeholder_math_stress.py tests/test_fra_stakeholder_api.py -v
```
- `test_fra_stakeholder_math_stress.py` verifies closed-form arithmetic, conservation laws across all empirical boundaries, TAS inverse-proportionality, Country/MUAC border deduplication, 12-month reconciliation, ReFuelEU SAF abatement ratios, single-flight `FL305+` math, and invalid-input handling.
