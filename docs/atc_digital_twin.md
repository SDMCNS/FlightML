# ATC Digital Twin: Pan-European 4D Trajectory Rebuild & Network Optimization Engine

## Overview

The **ATC Digital Twin** is an autonomous prescriptive airspace simulator within FlightML that reconstructs an **Ideal 4D Flight Trajectory** for commercial flights across the European Civil Aviation Conference (ECAC) airspace.

While Eurocontrol historical archives provide both pre-departure filed flight plans (**Planned**) and radar tracking logs (**Actual Flown**), historical flights routinely suffer from tactical ATC vectoring, military airspace doglegs, suboptimal cruise altitudes, airborne holding stacks, and reactionary delay contagion. The ATC Digital Twin simulates an omniscient, safety-first Air Traffic Control system that rebuilds flights in fully safe trajectories, minimizing delays, flight times, congestion, and environmental impact.

```
       [Filed Flight Plan (Planned)]
                     │
                     ▼
  [ATC Digital Twin 4D Rebuilder Engine] ◄─── [Airport Weather & Capacity Matrix]
                     │                         (>5 delays/hr = weather; <20 moves/hr = unconstrained)
                     ▼
       [Ideal 4D Flight Trajectory]
                     │
  ┌──────────────────┴──────────────────┐
  ▼                                     ▼
[4D Trajectory Map & Telemetry]      [Network-Wide Optimization Scorecard]
(Planned vs Actual vs Ideal)         (Delay, Fuel, CO2 & € EUR Savings)
```

---

## 1. Airport Weather & Capacity Classification Rules

To avoid external meteorological API dependencies and prevent fragile network lookups, local weather disruptions and airport throughput constraints are inferred directly from empirical flight delay clustering:

### Axiom 1: The Small Airport Capacity Axiom
$$\text{movements}(A, H) < 20 \implies C_{\text{eff}}(A, H) = \infty$$
* If an airport processes fewer than 20 total movements (departures + arrivals) during an hour, it has ample runway and terminal airspace capacity. Weather lookup is bypassed, and no capacity bottleneck is declared.

### Axiom 2: The Delay Cluster Weather Axiom
For airports with $\ge 20$ movements per hour:
$$\text{delayed\_flights}(A, H) > 5 \implies \text{Weather Impacted}$$
$$\text{delayed\_flights}(A, H) \le 5 \implies \text{Operational / Procedural / Turnaround Inefficiency}$$
* A flight is delayed if departure delay $\ge 15$ minutes or arrival delay $\ge 15$ minutes.
* **Weather-Impacted**: When $> 5$ flights suffer delays in the same hour, the disruption is environmental (severe convection, low visibility CAT III, gusting crosswinds). The ATC Digital Twin **respects** this real-world constraint by capping airport throughput to the observed acceptance rate:
  $$AAR_{\text{ideal}}(A, H) = \text{movements}_{\text{actual}}(A, H)$$
  Flights scheduled into these hours are metered smoothly via ground delay programs, converting high-burn airborne holding into zero-burn gate holds.
* **Non-Weather Inefficiency**: When $\le 5$ flights are delayed, the delay was caused by non-weather procedural friction, tactical vectoring, or turnaround buffer deficit. The ATC Digital Twin **resolves** these delays, restoring on-time pushback and direct routing.

---

## 2. Ideal Trajectory Reconstruction Physics

Each flight's ideal trajectory is reconstructed across four operational phases, adhering to a fundamental aviation constraint: **Standard Instrument Departures (SIDs) and Standard Terminal Arrival Routes (STARs) are mandatory terminal procedures that cannot be bypassed**:

### Phase 1: Unchangeable Departure Fixes Under FL100
* **Non-Negotiable Runway Sequencing**: All fixes flown under **FL100 (10,000 ft)** on departure are strictly **unchangeable runway sequencing and departure fixes**. They must be flown in the digital twin model *without modification*.
* Covers runway threshold roll ($FL0$), initial takeoff heading, noise abatement procedures, and SID turns up through the FL100 transition fix ($P_{\text{sid\_exit}}$).
* Continuous Climb Operations (CCO) are modeled along the SID climb corridor with optimal climb thrust.
* Pushback is scheduled on-time ($t_{\text{ideal}} = t_{\text{sched}}$) unless the departure hub is in a weather-restricted hour, in which case departure is scheduled into the next available runway slot.
* Taxi-out delay is eliminated, saving $50-150\text{ kg}$ of ground idle fuel.

### Phase 2: Authentic Airway Route Navigation Above FL100
* **No Unrealistic Point-to-Point Straight Lines**: Real air traffic does not fly an artificial ruler-straight line from departure airport to arrival airport. Above FL100, the aircraft follows the authentic en-route airway route corridor established by the filed flight plan (or actual radar track).
* **Vertical Profile Optimization (CCO / CDO / Cruise)**:
  * From the departure FL100 exit fix, the aircraft climbs continuously (Continuous Climb Operations) up to its **optimal cruising flight level** ($FL_{\text{opt}}$).
  * The flight cruises along the airway corridor waypoints at $FL_{\text{opt}}$ (e.g. FL360–FL390 for jets), eliminating low-altitude level-offs and cruise level-caps.
  * At Top of Descent (ToD), it descends continuously (Continuous Descent Operations) down to FL100 to meet the terminal arrival sequencing fixes.
* **Ukrainian & Russian Closed FIR Compliance**:
  * For conflict periods (February 2022 onwards, under EASA CZIB and sovereign airspace closures), Ukrainian FIRs (`UKBVFIR`, `UKDVFIR`, `UKFVFIR`, `UKLVFIR`, `UKOVFIR`), Russian FIRs (`UU*`, `UL*`, `UR*`, `US*`, `UN*`, `UE*`, `UH*`, `UI*`, `UW*`, `UMKK`), and Belarusian FIRs (`UMMV`) are essentially closed to international traffic.
  * **Violation Guard**: Closed FIRs are never considered viable routing space unless the flight plan legitimately took the aircraft over one of these FIRs to begin with. Flights that circumvented Ukraine are reconstructed along compliant European bypass corridors (PL, SK, HU, RO, RS, GR, TR).
* Total reconstructed path distance is:
  $$\text{dist}_{\text{ideal}} = \text{dist}_{\text{SID, <FL100}} + \text{dist}_{\text{enroute, >FL100}} + \text{dist}_{\text{STAR, <FL100}}$$

### Phase 3: Unchangeable Arrival Fixes Under FL100 & Holding Elimination
* **Non-Negotiable Runway Sequencing**: All fixes flown under **FL100 (10,000 ft)** on arrival down to touchdown ($FL0$) are strictly **unchangeable runway sequencing arrival fixes**. They must be flown in the digital twin model *without modification*.
* Covers terminal transition from FL100, downwind leg, base leg, final approach fix (FAF), and runway threshold alignment.
* **Holding Stacks Eliminated**: While the spatial geometry of the arrival sequencing is strictly flown, redundant circular holding loops inside terminal stacks (e.g. Bovingdon, Lambourne, Ockham, Biggin for London Heathrow) are eliminated:
  $$\text{holding\_duration}_{\text{ideal}} = 0.0\text{ min}$$
* **Continuous Descent Operations (CDO)**: Aircraft fly a smooth, low-noise, idle descent profile along the published arrival waypoints rather than stepped level-offs.

### Phase 4: Vertical Profile Optimization & 4D Deconfliction
* **Optimal Cruise FL**: Flights cruise at their optimal flight level determined by aircraft category (e.g., A320/B737 at FL360–FL390; widebodies at FL390–FL410), strictly respecting ICAO semicircular rules (Eastbound Odd FL, Westbound Even FL).
* All flights are cross-checked against a 4D spatial separation grid:
  $$\Delta d_{\text{horizontal}} \ge 5.0\text{ NM} \quad \text{or} \quad |\Delta z| \ge 1,000\text{ ft RVSM}$$

---

## 3. Multi-Objective Performance Accounting

For every flight, the ATC Digital Twin calculates the three-way differential:

$$\mathbf{Planned} \longleftrightarrow \mathbf{Actual\ Flown} \longleftrightarrow \mathbf{Ideal\ Digital\ Twin}$$

| Performance Metric | Formulation | Notes |
| :--- | :--- | :--- |
| **Air Time Saved** | $\Delta t_{\text{air}} = t_{\text{air, actual}} - t_{\text{air, ideal}}$ | Minutes saved by eliminating route extensions and holding |
| **Delay Prevented** | $\Delta t_{\text{delay}} = \max(0, \text{delay}_{\text{actual}} - \text{delay}_{\text{ideal}})$ | Total departure and arrival delay minutes eliminated |
| **Fuel Burn Saved** | $\Delta F = F_{\text{actual}} - F_{\text{ideal}}$ | Kinematic calculation via OpenAP WRAP / ICAO Engine Databank |
| **CO₂ Emissions Avoided** | $\Delta \text{CO}_2 = \Delta F \times 3.15$ | Standard ICAO Doc 9889 carbon factor |
| **Fuel Cost Saved (€)** | $\Delta C_{\text{fuel}} = \Delta F \times P_{\text{fuel, EIA}}(\text{period})$ | EIA weekly jet fuel spot price converted to EUR |
| **Passenger EU261 Savings** | Flights with delay $\ge 180\text{ min}$ eliminated $\times €350$ | Statutory passenger compensation avoided |
| **CRCO Route Cost Savings** | Eurocontrol CRCO formula delta | Reduction in en-route navigation distance |

---

## 4. CLI Execution: `flightml atc-twin`

The CLI provides long-run processing of Eurocontrol traffic cycles:

```bash
# Run ATC Digital Twin on peak summer period (202507) across all flights
flightml atc-twin --period 202507

# Run on a specific date with a batch limit for rapid inspection
flightml atc-twin --period 202507 --date 2025-07-15 --max-flights 500

# Inspect generated dataset output
flightml atc-twin --period 202507 --summary
```

### Generated Datasets
* `data/digital_twin/atc_twin_{period}.parquet`: Comprehensive flight-level dataset containing Planned, Actual, and Ideal metrics for each flight.
* `data/digital_twin/atc_twin_trajectories_{period}.parquet`: High-fidelity 4D waypoint coordinates for ideal flights.
* `data/digital_twin/atc_twin_summary_{period}.json`: Network-wide executive summary and airport weather capacity matrix.

---

## 5. Dashboard Visualizations

### 5.1 4D Trajectory & RNP Profile Tab (`Single Flight`)
* Toggle: **✨ Show ATC Digital Twin: Ideal Trajectory**.
* Displays the **Ideal 4D Trajectory (solid emerald green)** alongside the **Actual Flown (solid purple)** and **Filed Planned (dashed blue)** routes on the interactive Folium map.
* Side-by-side comparison table: Planned vs. Actual vs. Ideal for Distance, Flight Time, Delay, Fuel, CO₂, and Total Cost.

### 5.2 Network Level Tab (`Multi-Level KPI Suite`)
* Dedicated section: **🤖 ATC Digital Twin: Pan-European Airspace Rebuild & Optimization**.
* Executive KPI scorecards displaying total delay minutes saved, fuel tons saved, CO₂ tons avoided, and net economic savings.
* Interactive chart: **Airport Demand Smoothing & Weather Capacity Bounds**, highlighting hours where airports were weather-impacted ($>5$ delays/hr) versus non-weather inefficiencies.

### 5.3 Airport Arrivals & Departures Board (FIDS)
* Real-time tri-state Flight Information Display System (**FIDS**) component available for any airport and date.
* Displays dedicated **Departures** and **Arrivals** boards comparing:
  * **Planned**: Filed scheduled off-block time / filed arrival time.
  * **Actual**: Real-world radar off-block / touchdown time with empirical delay.
  * **Ideal**: Digital Twin reconstructed on-time or metered slot time.
* Per-flight KPIs:
  * Delay minutes eliminated ($\Delta t_{\text{delay}}$).
  * Fuel saved ($\text{kg}$) & $\text{CO}_2$ avoided ($\text{kg}$).
  * Economic savings in Euros ($€$).
  * Weather restriction indicator (`⚡ Weather Restricted` when $>5$ delays/hr at the hub).
* Quick-filter buttons for major European hubs: London Heathrow (`EGLL`), Paris Charles de Gaulle (`LFPG`), Frankfurt (`EDDF`), Amsterdam Schiphol (`EHAM`), Madrid Barajas (`LEMD`), Rome Fiumicino (`LIRF`), etc.

---

## 6. Multi-Period Pan-European Validation Benchmark

The ATC Digital Twin has been executed and validated across the entire European Civil Aviation Conference (ECAC) operational envelope, processing **13,704,683 commercial flights** spanning all available Eurocontrol monthly cycles for 2024 and 2025 as well as the 1M-flight synthetic benchmark.

### 6.1 Multi-Cycle Performance Scorecard (16 Datasets)

| Dataset Cycle | Operational Context | Flights Evaluated | Jet Fuel Saved | CO₂ Mitigated | Economic Benefit Unlocked |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`demo_1m`** | Synthetic Benchmark | 1,000,000 | 822.2 kt | 2,590.0 kt | €1,135.7 Million |
| **`202402`** | 2024 Winter Trough | 641,952 | 598.8 kt | 1,886.1 kt | €771.1 Million |
| **`202406`** | 2024 Early Summer | 935,934 | 735.6 kt | 2,317.3 kt | €1,195.6 Million |
| **`202410`** | 2024 Autumn Shoulder | 891,648 | 729.8 kt | 2,299.0 kt | €1,001.5 Million |
| **`202411`** | 2024 November Shoulder | 714,083 | 625.9 kt | 1,971.6 kt | €834.9 Million |
| **`202412`** | 2024 Holiday Peak | 732,074 | 693.2 kt | 2,183.5 kt | €933.1 Million |
| **`202501`** | 2025 Winter Low | 691,278 | 657.5 kt | 2,071.1 kt | €847.5 Million |
| **`202502`** | 2025 Late Winter | 656,458 | 608.0 kt | 1,915.2 kt | €761.8 Million |
| **`202503`** | 2025 Spring Ramp | 759,566 | 670.5 kt | 2,112.2 kt | €835.3 Million |
| **`202504`** | 2025 Easter Peak | 848,673 | 716.6 kt | 2,257.4 kt | €936.7 Million |
| **`202505`** | 2025 Late Spring | 926,106 | 773.9 kt | 2,437.7 kt | €1,048.5 Million |
| **`202506`** | 2025 Early Summer | 957,457 | 739.1 kt | 2,328.2 kt | €1,087.5 Million |
| **`202507`** | 2025 Summer Peak | 1,019,405 | 757.8 kt | 2,394.5 kt | €1,243.7 Million |
| **`202508`** | 2025 August Peak | 1,027,054 | 760.1 kt | 2,401.8 kt | €1,165.1 Million |
| **`202509`** | 2025 Late Summer | 968,854 | 766.7 kt | 2,415.0 kt | €1,116.0 Million |
| **`202510`** | 2025 Autumn Shoulder | 934,141 | 787.5 kt | 2,480.6 kt | €1,070.8 Million |
| **Total** | **All 16 Datasets** | **13,704,683** | **11,437.3 kt** | **36,061.2 kt** | **€15.98 Billion** |

### 6.2 Streaming & Memory-Capped Processing Architecture
To scale trajectory reconstruction to tens of millions of flights without memory exhaustion:
* **Batch Trajectory Pre-Fetching**: Pre-queries actual radar and filed trajectories in 2,000-flight slices, indexing them into local in-memory groupings and avoiding millions of discrete SQL queries.
* **Streaming PyArrow Parquet Writer**: Ideal 4D trajectory waypoints are streamed directly to `data/digital_twin/atc_twin_trajectories_{period}.parquet` in serialized Arrow record batches, capping process memory consumption to $<500\text{ MB}$ even during 1,000,000+ flight cycle evaluations.
* **Batch Runner**: Autonomous orchestration via `scripts/run_all_atc_twin_periods.py` with automatic progress reporting, speed benchmarking, and crash-resilient dataset completion verification.
