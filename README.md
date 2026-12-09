# FlightML ✈️

[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![DuckDB Powered](https://img.shields.io/badge/Storage-DuckDB%20%2B%20Apache%20Parquet-orange.svg)](https://duckdb.org/)
[![Documentation](https://img.shields.io/badge/Docs-Complete%20Guide-green.svg)](docs/index.md)

**A high-performance Python aviation intelligence library, interactive simulation workbench, REST API, LLM MCP/QLoRa, and CLI for Global Airspace Network Analytics, 4D Trajectory Physics, Environmental & Eurocontrol CRCO Cost Accounting (`€ EUR`), and Prescriptive Operations Research.**

---

> [!IMPORTANT]
> ### 🔒 Data Access & Eurocontrol OneSky Online Compliance Notice
> **Eurocontrol Research Data Access Prerequisite**:
> The underlying aeronautical traffic, flight plans, and 4D radar trajectory archives supported by FlightML (such as Eurocontrol DDR2 / PRISME / R-NEST datasets) are **proprietary and not for public consumption or redistribution**.
>
> To access or download raw historical datasets, researchers and organizations **must have an approved user account on Eurocontrol's OneSky Online portal** ([https://www.eurocontrol.int/](https://www.eurocontrol.int/)) with institutional access granted to the **Demand Data Repository (DDR)** under Eurocontrol's Data Dissemination Policy and standard Research Agreement.
>
> **Synthetic Example Outputs Policy**:
> In accordance with Eurocontrol data dissemination terms, commercial confidentiality, and GDPR requirements, **all sample output tables, flight identifiers (e.g., `900104215`), aircraft tail registrations (e.g., `G-SYNA`, `EI-SYNB`), and aggregate statistics shown in this documentation are realistic synthetic records** generated to illustrate table schemas and platform capabilities without exposing proprietary archive rows.

---

## 📖 Documentation Suite

Detailed manuals and developer guides are located in the [**`docs/`**](docs/index.md) directory:

- 🚀 [**Quickstart Guide**](docs/quickstart.md): Installation, dataset directory layout, dashboard launch, and first steps.
- 🐍 [**Python Library Guide**](docs/library_guide.md): Developer guide with complete Python code recipes for all modules.
- 💻 [**CLI Reference Manual**](docs/cli_reference.md): Exhaustive guide for all 50+ `flightml` terminal commands and synthetic sample outputs (supports `--json`).
- 🌐 [**REST API Reference**](docs/rest_api.md): Complete FastAPI endpoints catalog, request/response schemas, and Swagger docs.
- 🏛️ [**Architecture & Methodology**](docs/architecture.md): DuckDB columnar execution, ICAO GANP & Eurocontrol PRU formulas, OpenAP & ICAO EDB v32B physics, Eurocontrol CRCO charges (`€`), operations research models, and v4 neural architectures.
- 🛣️ [**Free Route Airspace (FRA) Analysis & Forecaster**](docs/free_route_airspace.md): FIR boundary inefficiency analytics, 7 prime choke points, multi-season synthesis, 11.12M Eurocontrol baseline reconciliation, detour/CO₂ % deviations, and 20-year ReFuelEU SAF forecasting.
- 📊 [**Standalone Stakeholder Dashboards (FRA & TOC/TOD Optimiser)**](docs/stakeholder_dashboards.md): Interactive React + FastAPI web applications at `/fra-dashboard` ([FRA Guide](frontend-fra/README.md)) and `/toc-tod-optimiser` ([Vertical Optimiser Guide](frontend-vertical/README.md)), featuring live **Tune Formulae** what-if parameter override modals, ECAC-wide FIR maps, flight-level drilldowns, and synoptic METAR weather verification.
- 🤖 [**ATC Digital Twin & 4D Airspace Rebuilder**](docs/atc_digital_twin.md): Autonomous prescriptive simulation rebuilding safe 4D trajectories with mandatory departure SIDs, arrival STARs, Free Route Airspace (FRA) direct en-route geodesy, Ukrainian/Russian conflict airspace compliance, holding stack elimination, airport weather/capacity classification, and airport-level arrivals/departures board (FIDS).
- 🤖 [**EuroAvia LLM: Fine-Tuning, MCP Tools & 5-Stage Evaluation**](docs/llm_training_and_evaluation.md): Domain-specific aeronautical LLM training corpus engine, QLoRA 4-bit fine-tuning pipeline, complete MCP server tool coverage, and 5-stage benchmark evaluation.
- 🤖 [**Model Context Protocol (MCP) Server Guide**](docs/mcp_server.md): Exposing FlightML tools to local LLMs (LM Studio, Claude Desktop, Cursor) via MCP.
- 💬 [**LM Studio + Qwen 2.5 Coder Example Transcript**](docs/mcp_example_lmstudio.md): End-to-end multi-turn transcript querying flight telemetry, calculating punctuality, and rendering markdown tables.
- 🧳 [**Passenger Travel Copilot & Multi-Leg Journey Predictor**](docs/passenger_copilot.md): Dedicated public travel intelligence assessing direct and multi-leg connections, automatic seasonal archive selection, Minimum Connection Times (MCT), live 7-day weather forecasts, statutory EU261 compensation entitlements, and full `--debug` data provenance.

---

## ✨ Platform Capabilities

FlightML fuses multi-gigabyte 4D trajectories, global aeronautical navigation databases (**86,280 5-letter RNAV waypoints**, **17,090 VHF navaids**, **48,405 runways**, **30,192 VHF radio frequencies**), aircraft performance models (**OpenAP** & **ICAO Engine Emissions Databank v32B**), **Eurocontrol CRCO en-route unit rates (`€`)**, and historical **IEM ASOS/METAR & Open-Meteo ERA5 upper-air meteorology**:

- **🛣️ Free Route Airspace (FRA) FIR Boundary Inefficiency & Forecasting Engine**: Quantifies lateral and vertical routing inefficiencies at national FIR boundaries, identifies boundaries already operating cross-border directness (NEFRA, SECSI, SEE FRA), pinpoints the **7 Prime Bottlenecks** (`EGTT_LFFF`, `EDUU_EDVV`, `LFFF_LFMM`, `LFFF_LSAS`, `EGTT_EISN`, `LFMM_LIRR`, `LIRR_LIBB`), reconciles full-year Eurocontrol traffic across **12 contiguous monthly archives (202411 to 202510, 10.2M DDR2 trajectories; 11,124,247 European flights in 2025; ~6.4M boundary crossings on prime choke points)**, tracks lateral detour and carbon percentage deviations, models **EU ReFuelEU Aviation SAF blending mandates** (2% in 2025 -> 42% in 2045), and evaluates 1, 5, and 20-year multi-horizon benefits across 4 energy price regimes with both empirical 12-month and 3-season baseline extrapolation.
- **🌐 Standalone FRA Stakeholder Dashboard (`/fra-dashboard`)**: Dedicated, single-viewport React + Leaflet executive interface (`frontend-fra/`, [README](frontend-fra/README.md)) for European ANSPs and policymakers. Supports unified Country/UAC (including MUAC) and FIR-level filtering, color-coded shared FIR gateway maps, 12-month seasonality & 20-year SAF forecasting, FL305+ flight-level drilldowns, All-ECAC executive report exports, and an interactive **Tune Formulae** modal to inspect equations and temporarily override counterfactual coefficients (`realization_rate`, `cruise_tas_kts`, `kg_fuel_per_nm`, `co2_per_kg_fuel`, `jet_a_eur_per_kg`, traffic growth, SAF lifecycle reduction).
- **📉 Standalone TOC/TOD & Vertical Profile (CCO/CDO) Optimiser (`/toc-tod-optimiser`)**: Dedicated ECAC-to-ECAC commercial fixed-wing (`>= FL100`, excluding rotorcraft and capping turboprops at `<= FL250`) vertical efficiency dashboard (`frontend-vertical/`, [README](frontend-vertical/README.md)). Ranks city pairs by climb/descent level-off waste, cruise level-capping penalties, and holding burn (strictly excluding horizontal direct routing), renders 3-curve Vertical Situation Displays (Planned vs. Actual vs. Ideal), tracks 12-month FIR interruption scorecards, performs two-stage METAR weather attribution (`confirmed_weather` vs. `unconfirmed_delay`), and provides a live **Tune Formulae** parameter override modal.
- **🤖 ATC Digital Twin & 4D Airspace Rebuilder Engine**: Prescriptive airspace simulation that synthesizes pre-departure filed flight plans and empirical radar tracks to rebuild every commercial flight into an authentic, realistic 4D flight trajectory. Preserves all fixes flown under **FL100 (10,000 ft)** as strictly unchangeable runway sequencing arrival and departure procedures (touchdown/takeoff, noise abatement, downwind, base, final approach). Replaces unrealistic point-to-point straight lines with authentic airway route corridors flown at optimal cruising levels ($FL_{\text{opt}}$), continuous climb (CCO), continuous descent (CDO), and total holding stack elimination. Strictly respects closed Ukrainian and Russian FIRs unless legitimately filed, routing along compliant European bypass corridors. Classifies airport weather and capacity bottlenecks directly from empirical delay clustering ($>5$ delays/hr = weather; $<20$ moves/hr = unconstrained) without external meteorological APIs, calculating three-way Planned vs Actual vs Ideal metrics for delays, air time, fuel, $\text{CO}_2$, and airline operational savings.
- **🛫 Airport-Level Arrivals & Departures Board (FIDS)**: Interactive airport flight information display system providing tri-state comparisons (Planned, Flown, Ideal) for any European airport on any calendar day. Tracks scheduled vs actual vs ideal off-block/touchdown times, delay minutes eliminated, weather disruption alerts, and fuel/carbon savings per flight.
- **🤖 EuroAvia LLM Corpus, QLoRA Fine-Tuning & 5-Stage Benchmark Evaluation**: Built-in automated domain instruction corpus generator covering all FlightML modules; parameter-efficient 4-bit QLoRA fine-tuning for consumer GPUs; and a 5-stage evaluation benchmark (`scripts/run_5stage_eval.py`) rigorously testing pure deterministic CLI math vs base foundation models vs domain fine-tuned models vs MCP tool-calling agents.
- **🔌 Full-Coverage Model Context Protocol (MCP) Server & CLI `--json` Support**: Complete end-user tool coverage exposing single-flight telemetry, CDO/CCO profiling, fuel/emissions, CRCO fees, taxi-out delays, PRU KPIs, FRA boundaries, and prescriptive tail swaps directly to AI agents (LM Studio, Claude Desktop, Cursor) with structured JSON serialization across all terminal commands.
- **📄 High-DPI Offline Static HTML Exporter**: Generates self-contained, publication-ready offline HTML reports with embedded high-DPI Base64 charts, KPI scorecards in Euros (`€`), styled league tables, and full Eurocontrol 12-month calendar figures.
- **🧠 128D Flight2Vec Hypersphere & Explainable Operational Twins**: Self-supervised trajectory embeddings capturing kinematic, temporal, and spatial flight profiles, with commercial aircraft taxonomy filtering (excluding helicopters and turboprops from commercial jets) and human-readable similarity explanations.
- **⚡ Spatio-Temporal Graph WaveNet (`ST-GNN`) & Runway Capacity Saturation**: Models multi-horizon European delay propagation ($t=0\text{h}, 1\text{h}, 2\text{h}, 4\text{h}, 6\text{h}$), physical airport runway throughput limits, point-queue bottlenecks under empirical saturation ($U \approx 99\%$), and knock-on reactionary delays along aircraft tail rotations (`ac_reg`).
- **🌪️ 4D Airspace (FIR) Closure Counterfactual Simulator**: Simulates temporary FIR closures (e.g., Swiss LSASFIR, French LFFFFIR), predicting tactical traffic rerouting, nautical mile extensions, extra fuel burn & $\text{CO}_2$, airline operating losses (`€ EUR`), and non-linear recovery backlog curves.
- **🤝 Multi-Agent RL (`MARL`) ATFM Slot Gaming & Nash Equilibrium**: Decentralized airline digital twin simulation with transparent infilled domain assumptions (connecting passenger banks, EU261 liabilities, EASA crew duty limits), 10-step blow-by-blow decision logs, Pareto-improving bilateral slot swaps, and per-airline balance sheet economics.
- **🧳 Passenger Travel Copilot & Itinerary Delay Risk**: Public-facing journey intelligence assessing direct and multi-leg connections (e.g. Shannon to Brussels via Heathrow, Madrid to London), automatic seasonal Eurocontrol archive matching, empirical delay distributions by day-of-week and departure wave, Minimum Connection Times (MCT) and missed connection probabilities, biometric gate conformance (20m cutoff), live 7-day airport weather forecasts, statutory EU261/UK261 compensation entitlements, and full `--debug` data provenance accounting.
- **🔬 Physics-Informed Neural Networks (`PINN`) & Contrail Surrogate**: Reconstructs unknown takeoff mass ($M_0$) from 4D climb telemetry and provides sub-millisecond evaluation of Schmidt-Appleman persistent contrail radiative forcing ($mW/m^2$).
- **🗺️ $5^\circ \times 5^\circ$ Hourly Airspace Saturation & 4D Conflict Maps**: Period-averaged hourly flight density, peak traffic load, vertical climb/descent share, Dynamic Complexity Index, and 1-minute interpolated 4D co-altitude proximity detection (`< 5 nm` / `< 1,000 ft`).
- **📏 ICAO GANP & Eurocontrol PRU KPI Suite**: Complete implementation of **KPI02** (Additional Taxi-Out Time `ATOT`), **KPI04** (`KEP` Filed En-Route Extension), **KPI05** (`KEA` Actual En-Route Extension & Tactical ATC Attribution), **KPI08** (40 nm `ASMA` Terminal Transit Time), **KPI17** (Continuous Climb Operations `CCO`), and **KPI19** (Continuous Descent Operations `CDO` & Cruise Level-Capping).
- **🌱 OpenAP Fuel Burn, ICAO EDB v32B LTO Emissions & Contrail Physics**: Quantifies trajectory detour fuel waste, terminal holding penalties, ground taxi queue $\text{NO}_x / \text{CO} / \text{HC} / \text{nvPM}$ soot emissions, and **Schmidt-Appleman persistent contrail (`ISSR`)** radiative forcing (`CO₂e`).
- **💶 Eurocontrol CRCO Route Charges & Weekly Jet-A Spot Pricing (`€ EUR`)**: Computes exact FIR-by-FIR Service Units (`SU`) and en-route navigation fees (`€`), weekly EIA/Platts Jet-A spot fuel costs in Euros (`€`), Direct Operating Cost (DOC) allocation, and Corridor Route-Charge Avoidance vs. Fuel Burn trade-offs.
- **🔮 Prescriptive Operations Research & Stress Testing**: Includes **Network-Wide Hub Tail-Swap Recovery (`Tail A ⇄ Tail B`)**, **Ration-by-Schedule Ground Delay Program (`GDP` / ATFM Slot) Optimization** with date bounds, **Turnaround Buffer Sensitivity**, and **Multi-Operator Fleet Shock Contagion Curves**.
- **📈 Multi-Period Longitudinal Intelligence & Airspace Forecasting**: Contemporary Year-over-Year (YoY) cohort matching across ingested monthly archives, 3-season demand/delay elasticity curves (Winter Trough, Summer Peak, Autumn Shoulder), forward sector capacity breach prediction, and **Period-Wide Repeat Offender Route and Operator Delay Contagion Detection**.

---

## 📦 Installation

```bash
git clone https://github.com/SDMCNS/FlightML.git
cd FlightML
pip install -e .
```

### Optional Extras

```bash
# Graph Neural Network support (PyTorch)
pip install -e ".[gnn]"

# Testing & development dependencies
pip install -e ".[dev]"
```

---

## 📥 Data Ingestion & Initial Setup

FlightML operates on high-speed, column-partitioned Apache Parquet files backed by DuckDB. Before running analyses, initialize external navigation references and ingest your historical traffic periods:

### Step 1: Compile Aeronautical References (`flightml external-data`)

Compiles bundled open aeronautical references (OpenAP aircraft drag polars, turbofan engine performance envelopes, ICAO Engine Emissions Databank v32B, global 5-letter RNAV waypoints, radio navaids, and Eurocontrol CRCO FIR charging rates) into DuckDB Parquet tables:

```bash
flightml external-data
```

### Step 2: Ingest Traffic Archives (`flightml ingest-archive`)

Ingest raw monthly Eurocontrol traffic archive zip files in a single automated step:

```bash
flightml ingest-archive data/202510.zip
```

The ingestion engine automatically:
1. Extracts the archive into local staging.
2. Identifies and parses flight plans, radar trajectories, FIR boundary crossings, and airport pairs.
3. Converts raw CSV tables into partitioned, compressed Apache Parquet under `flightml/data/parquet/periods/{period_id}`.

*(Alternative: If raw CSV files are already placed in `flightml/data/`, run `flightml convert --include-trajectories`.)*

### Step 3: Verify Ingested Periods (`flightml list-periods`)

Users are free to download and ingest any monthly archive from Eurocontrol DDR2 (e.g. `202510.zip`, `202406.zip`). Once ingested, `flightml list-periods` dynamically displays all ready periods:

```bash
flightml list-periods
```

```text
       Available Aviation Data Periods (Example)
┌───────────┬─────────────────────────────┐
│ Period ID │ Status                      │
├───────────┼─────────────────────────────┤
│ 202410    │ Ready (Parquet Partitioned) │
│ 202510    │ Ready (Parquet Partitioned) │
└───────────┴─────────────────────────────┘
```

Once ingested, all CLI commands, API endpoints, and dashboard tabs operate with high-speed columnar performance.

---

## 🖥️ Synthetic CLI Output Examples

Below are representative terminal outputs illustrating FlightML's Rich tables using **synthetic sample data** (all costs in **Euros `€`**).

### 1. Global Dataset Summary (`flightml summary`)

```bash
flightml summary --period 202510
```

```text
                       ✈️  FlightML Dataset Overview (Synthetic Sample)
┌─────────────────────────────┬────────────────────────────────────────────┐
│ Metric                      │ Value                                      │
├─────────────────────────────┼────────────────────────────────────────────┤
│ Total Processed Flights     │ 842,500                                    │
│ Unique Aircraft Operators   │ 740                                        │
│ Origin Airports (ADEP)      │ 1,580                                      │
│ Destination Airports (ADES) │ 1,595                                      │
│ Date Coverage               │ 2025-10-01 00:00:00 to 2025-10-31 23:59:00 │
│ Mean Departure Delay        │ 5.12 min                                   │
│ Mean Arrival Delay          │ 4.85 min                                   │
│ Airports Catalog            │ 86,336                                     │
│ Runways Catalog             │ 48,405                                     │
│ FIR Airspaces Catalog       │ 170                                        │
└─────────────────────────────┴────────────────────────────────────────────┘
```

---

### 2. ICAO GANP & Eurocontrol PRU Scorecard (`flightml pru-kpis`)

```bash
flightml pru-kpis 900104215 --period 202510
```

```text
     📏 ICAO GANP & Eurocontrol PRU Scorecard: ECTRL 900104215 (Synthetic)
┌──────────────────────────────────┬───────────────────────────────────────────┐
│ Indicator                        │ Value & Operational Verdict               │
├──────────────────────────────────┼───────────────────────────────────────────┤
│ Route & Aircraft                 │ EGLL ➔ LIRF (SYN A320, Reg: G-SYNA)       │
│ Great-Circle O-D Distance        │ 780.4 nm                                  │
│ KPI04 (KEP Filed Extension >40nm)│ 4.18% (Filed En-Route: 731.2 nm)          │
│ KPI05 (KEA Actual Extension >40n)│ 2.64% (Actual En-Route: 720.4 nm)         │
│ Tactical ATC Delta (KEA - KEP)   │ -1.54% (-10.8 nm — ATC_TACTICAL_SHORTCUT) │
│ KPI08 ASMA (40nm Terminal Time)  │ 19.4 min (+3.2 min additional vs p20)     │
│ KPI19 Cruise Flight Level        │ Max FL350 vs Req FL370 (CAPPED -20 FL)    │
│ Cruise Level-Cap Fuel Penalty    │ +58.4 kg Jet-A (+184.5 kg CO₂)            │
└──────────────────────────────────┴───────────────────────────────────────────┘
```

---

### 3. Fuel Burn, Eurocontrol CRCO Charges & LTO Emissions (`flightml crco-cost` & `flightml taxi-out`)

```bash
flightml crco-cost 900104215 --period 202510
```

```text
   💶 Eurocontrol CRCO Route Charges & Direct Operating Cost: ECTRL 900104215
┌────────────────────────────┬────────────────────────────────────────────────┐
│ Metric                     │ Value (EUR €)                                  │
├────────────────────────────┼────────────────────────────────────────────────┤
│ Aircraft Type & MTOW       │ A320 (78.0 metric tons | Weight Factor: 1.249) │
│ Total CRCO Service Units   │ 18.04 SU (1,444.5 km across 3 FIRs)            │
│ Actual CRCO En-Route Fee   │ €1,584.20 EUR (Filed: €1,612.80 EUR)           │
│ Estimated Total Jet-A Fuel │ 4,620.0 kg (€2,966.50 EUR @ €0.6421/kg)        │
│ Excess Detour & Hold Cost  │ €142.80 EUR (222.4 kg excess Jet-A)            │
│ Total Direct Route Cost    │ €4,550.70 EUR (34.8% CRCO share)               │
└────────────────────────────┴────────────────────────────────────────────────┘
```

---

### 4. Prescriptive Hub Tail-Swap Recovery (`flightml tail-swaps`)

```bash
flightml tail-swaps --period 202510
```

```text
        🔄 Prescriptive Hub Tail-Swap Recovery Schedule (Synthetic Sample)
┌────────────┬──────┬──────┬──────┬───────────────────┬────────────┬───────────┬─────────────┐
│ Date       │ Hub  │ Oper │ AC   │ Tail Swap Pair    │ Base Delay │ Post-Swap │ Saved (€)   │
├────────────┼──────┼──────┼──────┼───────────────────┼────────────┼───────────┼─────────────┤
│ 2025-10-04 │ EGSS │ SYN  │ B738 │ EI-SYNA ⇄ EI-SYNB │    118 min │     0 min │ €10,384 EUR │
│ 2025-10-09 │ EGLL │ SYN  │ A320 │ G-SYNC  ⇄ G-SYND  │     84 min │     6 min │  €6,864 EUR │
│ 2025-10-14 │ EDDF │ SYN  │ A321 │ D-SYNE  ⇄ D-SYNF  │     72 min │     0 min │  €6,336 EUR │
└────────────┴──────┴──────┴──────┴───────────────────┴────────────┴───────────┴─────────────┘
```

---

### 5. 4D Co-Altitude Airspace Proximity & Complexity Scan (`flightml airspace-conflicts`)

```bash
flightml airspace-conflicts --period 202510 --hour 10 --sep-nm 5.0
```

```text
    ⚠️ 4D Co-Altitude Airspace Proximity Scan (10:00–10:59 UTC, Synthetic Sample)
┌──────────┬───────────────────────────┬───────────────────────────┬──────────┬──────────┬──────────────┐
│ Epoch    │ Severity                  │ Aircraft Pair             │ Horiz    │ Vert     │ Coordinates  │
├──────────┼───────────────────────────┼───────────────────────────┼──────────┼──────────┼──────────────┤
│ 10:15:00 │ LOSS_OF_SEPARATION_ALERT  │ SYN #900104215 ⇄ SYN #908 │  2.14 nm │   200 ft │ 51.24°, 1.85°│
│ 10:30:00 │ HIGH_PROXIMITY            │ SYN #900112640 ⇄ SYN #914 │  3.82 nm │   400 ft │ 48.92°, 2.41°│
│ 10:45:00 │ HIGH_PROXIMITY            │ SYN #900119004 ⇄ SYN #921 │  4.45 nm │   600 ft │ 50.11°, 8.68°│
└──────────┴───────────────────────────┴───────────────────────────┴──────────┴──────────┴──────────────┘
```

### 6. Delay Contagion & Repeat Offender Routes (`flightml delay-offenders`)

```bash
flightml delay-offenders --period 202510 --type routes --top 3
```

```text
  City-Pair Routes Triggering Systemic Downstream Reactionary Delay Contagion (Synthetic Sample)
┌───────────┬────────────────────┬───────────────────┬──────────────────────────┬───────────────────┬─────────────────────┐
│ Route     │ Contagion Incident │ Avg Initial Delay │ Infected Downstream Legs │ Reactionary Delay │ Reactionary Cost €  │
├───────────┼────────────────────┼───────────────────┼──────────────────────────┼───────────────────┼─────────────────────┤
│ EIDW-EHAM │ 36 days            │ 48.6 min          │ 68 legs                  │ 27.1 hrs          │ €170,625 EUR        │
│ EDDB-LEPA │ 20 days            │ 57.5 min          │ 34 legs                  │ 10.6 hrs          │  €66,780 EUR        │
│ EGLL-EDDF │ 18 days            │ 42.1 min          │ 31 legs                  │  9.4 hrs          │  €59,220 EUR        │
└───────────┴────────────────────┴───────────────────┴──────────────────────────┴───────────────────┴─────────────────────┘
```

---

### 7. Free Route Airspace (FRA) Boundary Inefficiencies (`flightml fra-boundaries`)

```bash
flightml fra-boundaries --period 202510 --min-flights 500 --cross-border
```

```text
    🌐 Free Route Airspace (FRA) FIR Boundary Inefficiency & Prioritization League Table
┌───────────────────┬───────────────────┬─────────────┬────────────┬─────────────┬────────────┬─────────────────────────────┐
│ FIR Boundary Pair │ Sovereign States  │ Crossings   │ Detour NM  │ Directness  │ Priority   │ Classification              │
├───────────────────┼───────────────────┼─────────────┼────────────┼─────────────┼────────────┼─────────────────────────────┤
│ EGTT_LFFF         │ UK ↔ France       │ 128,450     │ 6.8 NM     │ 93.2%       │ 94.2       │ 🚨 PRIME_CANDIDATE_FRA      │
│ EDUU_EDVV         │ Rhein ↔ Hannover  │ 108,210     │ 5.8 NM     │ 94.1%       │ 91.5       │ 🚨 PRIME_CANDIDATE_FRA      │
│ LFFF_LFMM         │ Paris ↔ Marseille │  89,640     │ 6.2 NM     │ 93.8%       │ 88.9       │ 🚨 PRIME_CANDIDATE_FRA      │
│ LFFF_LSAS         │ France ↔ Swiss    │  76,820     │ 6.5 NM     │ 93.5%       │ 86.4       │ 🚨 PRIME_CANDIDATE_FRA      │
│ ENOR_ESAA         │ Norway ↔ Sweden   │  64,120     │ 1.2 NM     │ 98.4%       │ 12.1       │ 🟢 LIKELY_CROSS_BORDER_FRA  │
└───────────────────┴───────────────────┴─────────────┴────────────┴─────────────┴────────────┴─────────────────────────────┘
```

---

### 8. Multi-Horizon Free Route Airspace Benefits & SAF Mandates (`flightml fra-forecast`)

```bash
flightml fra-forecast --year 2025 --scope prime_only --growth 0.02 --realization 0.85
```

```text
  💰 Multi-Horizon Accumulated Benefits of Free Route Airspace (FRA) Harmonization (Prime 7)
┌───────────┬──────────────┬──────────────────┬──────────────┬────────────────────┬─────────────────────┬───────────────────┐
│ Horizon   │ Traffic Mult │ European Flights │ Crossings    │ Jet-A Saved (t)    │ Gross CO₂ Mitigated │ Median Savings €  │
├───────────┼──────────────┼──────────────────┼──────────────┼────────────────────┼─────────────────────┼───────────────────┤
│ 1 Year    │ 1.020x       │ ~11.35M flts     │ 6,554,470    │ 116,388 t          │ 367,786 t (-5.73%)  │ €77,348,322 EUR   │
│ 5 Years   │ 5.308x       │ ~59.05M flts     │ 34,109,725   │ 605,687 t          │ 1,913,972 t (-5.73%)│ €432,291,928 EUR  │
│ 20 Years  │ 24.783x      │ ~275.70M flts    │ 159,256,381  │ 2,827,920 t        │ 8,936,228 t (-5.73%)│ €2,717,219,594 EUR│
└───────────┴──────────────┴──────────────────┴──────────────┴────────────────────┴─────────────────────┴───────────────────┘
```

---

### 9. ATC Digital Twin: 4D Trajectory Rebuild & Network Optimization (`flightml atc-twin`)

The **ATC Digital Twin** is an autonomous prescriptive airspace simulator that synthesizes pre-departure filed flight plans (**Planned**) and empirical radar tracking logs (**Actual Flown**) to reconstruct an **Ideal 4D Flight Trajectory** for commercial traffic across European airspace:

- **Strict Terminal Procedure Preservation**: Fixes flown under **FL100 (10,000 ft)** on departure and arrival are non-negotiable runway sequencing legs (takeoff roll, noise abatement, downwind, base, final approach). These procedures are strictly preserved in the digital twin model *without modification*.
- **Authentic Airway Corridors Above FL100**: Eliminates artificial, unrealistic point-to-point straight lines. Above FL100, flights follow established airway routing corridors optimized for Continuous Climb Operations (CCO), optimal cruise flight level ($FL_{\text{opt}}$), and Continuous Descent Operations (CDO).
- **Conflict Airspace Compliance**: Strictly respects closed Ukrainian and Russian FIRs for post-February 2022 periods, steering flights along compliant European bypass corridors.
- **Zero-API Weather & Capacity Axioms**: Derives airport weather disruption and runway acceptance capacity directly from empirical delay clustering ($>5$ delays/hr = weather; $<20$ movements/hr = unconstrained headroom) without fragile external API dependencies.
- **Holding Stack Elimination**: Eliminates circular holding loops in terminal arrival stacks, replacing airborne holds with smooth gate and runway metering.
- **Airport Arrivals & Departures Board (FIDS)**: Interactive tri-state board comparing Planned, Actual Flown, and Ideal times, delays eliminated, and fuel saved for any European airport on any date.

```bash
# Display network optimization scorecard for benchmark dataset (1M flights)
flightml atc-twin --period demo_1m --summary
```

```text
┌─────────────── 🌐 Autonomous Prescriptive Airspace Simulator ───────────────┐
│ ✈️ FlightML ATC Digital Twin: 4D Trajectory Rebuild & Network Optimization  │
│                                                                             │
│ Data Cycle: demo_1m  |  Date Filter: Full Cycle Period  |  Max Flights: All │
│ Axioms: Airport movements < 20/hr → Unconstrained Headroom                  │
│ Hourly delays > 5 → Weather Capacity Cap (Zero external API dependencies)   │
└─────────────────────────────────────────────────────────────────────────────┘
          📊 ATC Digital Twin Network Optimization Summary (demo_1m)           
┌──────────────────────────────────────┬──────────────────────────────────────┐
│ Key Performance Indicator            │                 Achieved Improvement │
├──────────────────────────────────────┼──────────────────────────────────────┤
│ Total Flights Rebuilt & Deconflicted │                    1,000,000 flights │
│ Total Flight Air Time Saved          │                   -8,371,372 minutes │
│ Total Delay Minutes Eliminated       │                   -5,434,811 minutes │
│ Airborne Holding Stacks Eliminated   │       -177,227 holding minutes (100% │
│                                      │                          eliminated) │
│ Aviation Jet Fuel Saved              │   -822,247,276 kg (822,247.3 tonnes) │
│ CO₂ Emissions Avoided                │              -2,598,301.4 tonnes CO₂ │
│ Fuel Cost Savings                    │                      €698,909,582.47 │
│ EU261 Passenger Delay Compensation   │                        €5,509,000.00 │
│ Saved                                │                                      │
│ Turnaround & Reactionary Delay Costs │                      €428,878,675.30 │
│ Saved                                │                                      │
│ Total Economic Value Unlocked        │                    €1,135,702,655.36 │
└──────────────────────────────────────┴──────────────────────────────────────┘
```

```bash
# Rapid trajectory evaluation on a flight subset
flightml atc-twin --period demo_1m --max-flights 3
```

```text
               🤖 FlightML ATC Digital Twin: 4D Trajectory Rebuild (Synthetic Sample)
┌────────────┬───────────┬──────────┬──────────┬───────────┬─────────────┬─────────────┬─────────────┬───────────┐
│ Flight ID  │ Callsign  │ Route    │ AC Type  │ Opt FL    │ Actual Dist │ Ideal Dist  │ Delay Saved │ Saved (€) │
├────────────┼───────────┼──────────┼──────────┼───────────┼─────────────┼─────────────┼─────────────┼───────────┤
│ 291262109  │ SYN2109   │ EYVI-LGAV│ A320     │ FL360     │ 1,140.0 NM  │ 1,116.6 NM  │ 24.0 min    │ €2,184 EUR│
│ 291263506  │ SYN3506   │ EFHK-LGRP│ B738     │ FL370     │ 1,542.0 NM  │ 1,489.2 NM  │ 18.0 min    │ €1,850 EUR│
│ 291264812  │ SYN4812   │ EGLL-LFPG│ A321     │ FL270     │   224.0 NM  │   208.4 NM  │ 35.0 min    │ €3,120 EUR│
└────────────┴───────────┴──────────┴──────────┴───────────┴─────────────┴─────────────┴─────────────┴───────────┘
```

---

## 🖥️ Interactive Simulation Workbench (`flightml dashboard`)

Launch the simulation workbench:

```bash
flightml dashboard
```

Opens at **`http://localhost:8501`** organized into **8 primary operational categories**:

### 1. ✈️ Single Aircraft / Flight Views
- 🗺️ **4D Trajectory & Holdings**: Single-flight 4D radar track vs. filed plan vs. **ATC Digital Twin Ideal Trajectory** overlay, mandatory SID/STAR preservation, holding elimination, `KPI04 KEP` / `KPI05 KEA` / `KPI08 ASMA` / `KPI19` scorecard, and FIR dwell tables.
- 📉 **Vertical Profile: CDO & CCO**: Continuous Descent Operations (`CDO`) and Continuous Climb Operations (`CCO`) intermediate level-off detection, vertical profile charts, and network-wide cruise level-capping corridors.
- 🩺 **Delay & Diagnostics**: Multi-factor delay root-cause attribution and arrival runway braking action, density altitude, and stopping safety margins.
- 🌱 **Fuel & Emissions**: 3-way cruise altitude optimization, upper-air winds (`ESAD`), and ICAO Engine Emissions Databank (EDB v32B) LTO pollutants ($\text{NO}_x, \text{CO}, \text{nvPM}$).

### 2. 🌐 System-Level Summary & Analysis Views
- 🤖 **ATC Digital Twin Network Level View**: Pan-European macro scorecard aggregating total delay minutes saved, fuel tons conserved, $\text{CO}_2$ avoided, and net economic savings across all reconstructed flights, with hourly airport weather capacity bounds.
- 🛫 **Airport Arrivals & Departures Board (FIDS)**: Real-time tri-state flight board (Planned, Flown, Ideal) for any European hub (e.g. Heathrow, Charles de Gaulle, Frankfurt, Schiphol, Barajas) on any date, tracking delays eliminated, weather disruption flags, and fuel saved.
- 🌐 **Network Overview & Airspace Map**: Interactive **$5^\circ \times 5^\circ$ European Airspace Hourly Saturation & Complexity Map**, FIR & AUA saturation, `KPI02 ATOT` surface taxi delays, and VHF radio occupancy.
- 🛣️ **Free Route Airspace (FRA) Adherence**: Free Route directness metrics and ATS airway snapping.
- 📻 **VHF Frequency & ATC Workload**: Sector voice channel congestion and transmission occupancy models.

### 3. 📈 Longitudinal & Predictive Trends
- 📅 **Multi-Period Timeline & Fleet Evolution**: Cross-sectional KPIs across ingested monthly archives with contemporary YoY cohort filtering vs historical baselines.
- 📈 **Year-over-Year (YoY) & Seasonality**: Pairwise matched seasonal benchmarking across matching periods (e.g. Winter vs Winter, Summer vs Summer) and 3-season elasticity curves.
- 🔮 **Predictive Airspace Saturation Forecaster**: Forward-looking sector capacity breach predictor and dynamic spatial density hotspot mapping.
- 📉 **Airline Economics & Delay Contagion**: DOC cost breakdown, route charge avoidance detour detection, Single European Sky (SES) rate harmonization, airframe super-spreader flights, and period-wide repeat offender routes & operators.

### 4. 🔮 What-If Scenario Views
- **Scenario A**: Multi-Operator Turnaround Buffer Sensitivity (`+5m` to `+25m`)
- **Scenario B**: Adverse Weather & Runway Crosswind Capacity Collapse
- **Scenario C**: Multi-Operator Fleet Operational Shock Contagion Curves (`+15m` to `+90m`)
- **Scenario D**: Network-Wide Prescriptive Hub Tail-Swap Recovery Optimizer (`Tail A ⇄ Tail B`, `€`)
- **Scenario E**: 4D Co-Altitude Airspace Proximity & $5^\circ \times 5^\circ$ Complexity Map Scanner
- **Scenario F**: Ration-by-Schedule Ground Delay Program (`GDP` / ATFM Slot) Optimizer (`€`) with date selection

### 5. 🗺️ Information & Map Views
- 🗺️ **World Navaids & Aerodromes Explorer**: Global interactive map of 86,280 waypoints and 17,090 VHF navaids.
- 📖 **Methodology, KPI & PBN Reference**: Full mathematical reference for all 21 ICAO/Eurocontrol KPIs, plus dedicated **PBN / RNAV vs. RNP Specifications & Operational Requirements** navigation guide.

### 6. 💶 General Economic Views (€)
- 👯 **Twin-Flight Efficiency Benchmark**: Side-by-side comparison and interactive **Dual-Trajectory Map** (`Green` vs. `Red`) with lateral divergence pinpointing.
- 📅 **Recurring Series & Diurnal Trends**: Longitudinal day-over-day route tracking and diurnal departure bank congestion curves.

### 7. 🧪 Experimental AI & Machine Learning Lab
- 🧬 **Flight2Vec Latent Embeddings**: 128D contrastive trajectory foundation representations on unit hypersphere $\mathbb{S}^{127}$, sparse activation spectra, latent operational twin retrieval, and 2D PCA manifold projection.
- ⚖️ **PINN Aircraft Mass & Contrail Surrogate**: Inverts confidential Takeoff Gross Weight (TGW) and payload directly from kinematic climb telemetry via $T - D - mg\sin\gamma = ma$; ultra-fast ($<15\,\mu\text{s}$) thermodynamic Schmidt-Appleman and ISSR contrail radiative forcing neural surrogate.
- 🌐 **ST-GNN Delay Contagion Network**: Spatio-Temporal Graph WaveNet modeling multi-hop delay ripple contagion across European airport hubs and en-route sectors over 1h, 2h, 4h, and 6h forward horizons.
- 🌪️ **4D Trajectory & FIR Closure Simulator**: What-if simulation modeling temporary closure of a Flight Information Region (e.g. `LSASFIR`, `EDUUUIR`) from Time A to Time B; calculates 4D reroutes, extra distance, extra fuel/$\text{CO}_2$, ground delays, cancellations, and post-reopening recovery queue duration.
- 🎮 **Multi-Agent RL ATFM Slot Gaming**: Game-theoretic simulation of heterogeneous airline agents (Legacy, LCC, Hybrid, Cargo) competing under ATFM slot cuts, optimizing slot swaps, en-route speedups, and cancellations toward a Nash equilibrium.
- 🤖 **Multimodal Aeronautical Copilot Architecture (Epic 6 - Specification)**: Comprehensive design integrating Eurocontrol RAD, national AIPs, NOTAMs, and METAR/TAF (implementation deferred pending raw text ingestion pipelines).

### 8. 🧳 Passenger Travel Copilot & Itinerary Risk
- 🧳 **Passenger Journey & Delay Risk Copilot**: Direct and multi-leg connection assessments (e.g. Shannon to Brussels via Heathrow, Madrid to London), empirical delay distributions by day-of-week and departure wave, Minimum Connection Times (MCT) and biometric gate conformance (T5 20-min cutoff), compound hub weather impact, quantitative baggage misconnect risk, statutory EU261/UK261 passenger rights (€250–€600), and full `--debug` data provenance.

---

## 🌐 REST API Service

```bash
flightml serve --port 8000
```

- **Base URLs**:
  - Operational & Tactical API: `http://localhost:8000/api/v1`
  - Longitudinal, Predictive & Contagion API: `http://localhost:8000/api/v3`
  - FRA Stakeholder Dashboard SPA & API: `http://localhost:8000/fra-dashboard` (`/api/v1/fra-dashboard`)
  - TOC/TOD Vertical Optimiser SPA & API: `http://localhost:8000/toc-tod-optimiser` (`/api/v1/vertical-optimiser`)
- **Interactive Swagger UI**: `http://localhost:8000/docs`
- **Redoc Documentation**: `http://localhost:8000/redoc`

---

## 🧪 Testing

```bash
pytest tests -v
```

All 108 unit and integration tests pass cleanly.

---

## 📄 License

FlightML software code is licensed under the Apache License 2.0. Access to third-party aeronautical datasets remains subject to Eurocontrol's data dissemination terms and agreements.
