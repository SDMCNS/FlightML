"""
Isolated FastAPI router for the TOC/TOD & Vertical Profile (CCO/CDO) Optimiser Frontend.

Reuses FlightML's ATC Digital Twin outputs (`data/digital_twin/atc_twin_{period}.parquet`
and `atc_twin_trajectories_{period}.parquet`), `cdo_analyzer.py`, and `FIREngine`
without modifying `/cockpit` or any existing `/api/v1` or `/api/v3` contracts.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import shapely
from fastapi import APIRouter, HTTPException, Query
from shapely.geometry import mapping
from shapely.ops import unary_union

from flightml.config import CACHE_DIR, DATA_DIR
from flightml.data.dataset import FlightDataset
from flightml.eval.cdo_analyzer import analyze_vertical_profile_efficiency
from flightml.geo.fir_engine import FIREngine
from flightml.geo.fra_boundary_engine import ECAC_PREFIXES, is_ecac_airport, is_ecac_fir
from flightml.geo.geodesy import haversine_nm
from flightml.weather.delay_weather import analyze_delayed_flight_weather
from flightml.weather.metar_client import MetarClient

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/vertical-optimiser",
    tags=["TOC/TOD Vertical Optimiser"],
)

DIGITAL_TWIN_DIR = DATA_DIR / "digital_twin"
VERTICAL_CACHE_DIR = CACHE_DIR / "analysis" / "vertical_optimiser"
SYNOPTIC_REPO_PATH = DATA_DIR / "weather_repo" / "synoptic_metars.parquet"

# Helicopter / rotorcraft ICAO codes excluded from fixed-wing jet/turboprop CCO/CDO optimization
ROTORCRAFT_TYPES: set[str] = {
    "S92", "S76", "S61", "S64", "S70", "EC20", "EC25", "EC30", "EC35", "EC45", "EC55", "EC75",
    "H125", "H130", "H135", "H145", "H155", "H160", "H175", "H215", "H225", "AS32", "AS50",
    "AS55", "AS65", "A109", "A119", "A139", "A169", "A189", "AW39", "AW69", "AW89", "B06",
    "B212", "B407", "B412", "B429", "B505", "BK17", "MD52", "MD60", "R22", "R44", "R66",
    "NH90", "EH10", "MI8",
}

# Turboprop ICAO codes whose realistic service ceiling is <= FL250
TURBOPROP_TYPES: set[str] = {
    "AT43", "AT45", "AT46", "AT72", "AT73", "AT75", "AT76", "DH8A", "DH8B", "DH8C", "DH8D",
    "SF34", "SB20", "JS32", "JS41", "D328", "BE20", "B350", "PC12", "TBM7", "TBM8", "TBM9", "C208",
}

# In-memory caches (with file mtime tracking so disk rebuilds invalidate stale entries)
_CITY_PAIR_CACHE: dict[str, pd.DataFrame] = {}
_CITY_PAIR_CACHE_MTIME: dict[str, float] = {}
_FIR_VERTICAL_CACHE: dict[str, pd.DataFrame] = {}
_FIR_VERTICAL_CACHE_MTIME: dict[str, float] = {}
_FIR_ENGINE_CACHE: FIREngine | None = None
_FIR_GEOM_CACHE: dict[str, Any] | None = None
_SYNOPTIC_CACHE_MTIME: float = -1.0
_SYNOPTIC_COVERED_DAYS: set[tuple[str, str]] = set()
_SYNOPTIC_ADVERSE_DAYS: set[tuple[str, str]] = set()


def _load_synoptic_weather_evidence() -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    """
    Load harvested synoptic METAR evidence from `data/weather_repo/synoptic_metars.parquet`.
    Returns:
      (covered_airport_days, adverse_airport_days) where keys are `(ICAO, YYYY-MM-DD)`.
    """
    global _SYNOPTIC_CACHE_MTIME, _SYNOPTIC_COVERED_DAYS, _SYNOPTIC_ADVERSE_DAYS
    if not SYNOPTIC_REPO_PATH.exists():
        return set(), set()

    mtime = SYNOPTIC_REPO_PATH.stat().st_mtime
    if mtime == _SYNOPTIC_CACHE_MTIME and _SYNOPTIC_COVERED_DAYS:
        return _SYNOPTIC_COVERED_DAYS, _SYNOPTIC_ADVERSE_DAYS

    try:
        df = pd.read_parquet(SYNOPTIC_REPO_PATH)
    except Exception:
        return _SYNOPTIC_COVERED_DAYS, _SYNOPTIC_ADVERSE_DAYS

    covered: set[tuple[str, str]] = set()
    adverse: set[tuple[str, str]] = set()
    for _, r in df.iterrows():
        key = (str(r.get("icao", "")).upper(), str(r.get("date", "")))
        if not key[0] or not key[1]:
            continue
        covered.add(key)
        cat = str(r.get("flight_category") or "")
        wspd = r.get("wind_speed_kts")
        wgst = r.get("wind_gust_kts")
        vis = r.get("visibility_sm")
        ceil = r.get("ceiling_ft")
        raw = str(r.get("raw_metar") or "")
        is_adv = (
            cat in ("IFR", "LIFR")
            or (pd.notna(wspd) and float(wspd) >= 22.0)
            or (pd.notna(wgst) and float(wgst) >= 28.0)
            or (pd.notna(vis) and float(vis) <= 3.0)
            or (pd.notna(ceil) and float(ceil) <= 1500.0)
            or any(tok in raw for tok in ("TS", "FG", "FZ", "SN", "GR", "+RA"))
        )
        if is_adv:
            adverse.add(key)

    _SYNOPTIC_CACHE_MTIME = mtime
    _SYNOPTIC_COVERED_DAYS = covered
    _SYNOPTIC_ADVERSE_DAYS = adverse
    return covered, adverse


def _get_fir_engine() -> FIREngine:
    global _FIR_ENGINE_CACHE
    if _FIR_ENGINE_CACHE is None:
        _FIR_ENGINE_CACHE = FIREngine()
    return _FIR_ENGINE_CACHE


def _get_fir_geoms() -> dict[str, Any]:
    global _FIR_GEOM_CACHE
    if _FIR_GEOM_CACHE is not None:
        return _FIR_GEOM_CACHE
    fe = _get_fir_engine()
    grouped: dict[str, list[Any]] = {}
    for sector in fe.sectors:
        grouped.setdefault(sector.airspace_id, []).append(sector.polygon)
    _FIR_GEOM_CACHE = {
        fid: (unary_union(polys) if len(polys) > 1 else polys[0]).simplify(0.02, preserve_topology=True)
        for fid, polys in grouped.items()
    }
    return _FIR_GEOM_CACHE


def list_vertical_periods() -> list[str]:
    """List periods that have full ATC Digital Twin Parquet files (> 1 MB)."""
    if not DIGITAL_TWIN_DIR.exists():
        return []
    periods: list[str] = []
    for p in sorted(DIGITAL_TWIN_DIR.glob("atc_twin_[0-9]*.parquet"), reverse=True):
        if "trajectories" in p.name:
            continue
        if p.stat().st_size > 1_000_000:
            periods.append(p.stem.replace("atc_twin_", ""))
    return periods


def _default_period() -> str:
    avail = list_vertical_periods()
    if "202509" in avail:
        return "202509"
    return avail[0] if avail else "202509"


def _twin_paths(period: str) -> tuple[Path, Path]:
    summary_p = DIGITAL_TWIN_DIR / f"atc_twin_{period}.parquet"
    traj_p = DIGITAL_TWIN_DIR / f"atc_twin_trajectories_{period}.parquet"
    if not summary_p.exists():
        raise HTTPException(status_code=404, detail=f"ATC Digital Twin dataset not found for period '{period}'.")
    return summary_p, traj_p


def build_or_load_vertical_caches(
    period: str,
    force_rebuild: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build or load pre-aggregated City-Pair and Per-FIR CCO/CDO vertical efficiency caches
    for a given ATC Digital Twin period.
    """
    cp_cache_path = VERTICAL_CACHE_DIR / f"vertical_city_pairs_{period}.parquet"
    fir_cache_path = VERTICAL_CACHE_DIR / f"vertical_firs_{period}.parquet"

    if not force_rebuild and cp_cache_path.exists() and fir_cache_path.exists():
        cp_mtime = cp_cache_path.stat().st_mtime
        fir_mtime = fir_cache_path.stat().st_mtime
        if (
            period in _CITY_PAIR_CACHE
            and period in _FIR_VERTICAL_CACHE
            and _CITY_PAIR_CACHE_MTIME.get(period) == cp_mtime
            and _FIR_VERTICAL_CACHE_MTIME.get(period) == fir_mtime
        ):
            return _CITY_PAIR_CACHE[period], _FIR_VERTICAL_CACHE[period]
        try:
            cp_df = pd.read_parquet(cp_cache_path)
            fir_df = pd.read_parquet(fir_cache_path)
            _CITY_PAIR_CACHE[period] = cp_df
            _FIR_VERTICAL_CACHE[period] = fir_df
            _CITY_PAIR_CACHE_MTIME[period] = cp_mtime
            _FIR_VERTICAL_CACHE_MTIME[period] = fir_mtime
            return cp_df, fir_df
        except Exception:
            pass

    summary_p, _ = _twin_paths(period)
    ds = FlightDataset(period=period)
    con = duckdb.connect()

    src_twin = str(summary_p).replace("\\", "/")
    ecac_pfx_sql = ", ".join(f"'{p}'" for p in sorted(ECAC_PREFIXES))
    rotor_sql = ", ".join(f"'{x}'" for x in sorted(ROTORCRAFT_TYPES))
    tprop_sql = ", ".join(f"'{x}'" for x in sorted(TURBOPROP_TYPES))

    opt_fl_expr = f"CASE WHEN UPPER(t.ac_type) IN ({tprop_sql}) THEN LEAST(COALESCE(t.optimal_cruise_fl, 250), 250) ELSE COALESCE(t.optimal_cruise_fl, 0) END"
    flown_fl_expr = "COALESCE(NULLIF(ac.true_flown_fl, 0), t.flown_cruise_fl, 0)"

    # 1. Empirical <FL245 level-off detection across 100% of ECAC-to-ECAC fixed-wing flights >= FL100
    lvl_sql = f"""
        WITH ecac_f AS (
            SELECT ectrl_id, adep, ades
            FROM flights
            WHERE SUBSTR(UPPER(adep), 1, 2) IN ({ecac_pfx_sql})
              AND SUBSTR(UPPER(ades), 1, 2) IN ({ecac_pfx_sql})
              AND UPPER(COALESCE(ac_type, '')) NOT IN ({rotor_sql})
        ),
        pts AS (
            SELECT
                t.ectrl_id,
                f.adep,
                f.ades,
                t.flight_level,
                t.latitude,
                t.longitude,
                LEAD(t.flight_level) OVER (PARTITION BY t.ectrl_id ORDER BY t.seq_num) AS next_fl,
                MAX(t.flight_level) OVER (PARTITION BY t.ectrl_id) AS max_fl,
                ROW_NUMBER() OVER (PARTITION BY t.ectrl_id ORDER BY t.seq_num) AS rn,
                COUNT(*) OVER (PARTITION BY t.ectrl_id) AS cnt
            FROM trajectory_actual t
            JOIN ecac_f f ON t.ectrl_id = f.ectrl_id
        )
        SELECT
            ectrl_id,
            adep,
            ades,
            flight_level,
            latitude,
            longitude,
            CASE WHEN rn < cnt * 0.45 THEN 'climb' ELSE 'descent' END AS phase
        FROM pts
        WHERE next_fl IS NOT NULL
          AND flight_level BETWEEN 50 AND 245
          AND max_fl >= 260
          AND ABS(next_fl - flight_level) <= 1.0
    """
    lvl_pts = ds.cursor.execute(lvl_sql).df()

    # Aggregate empirical level-off events per city pair (35 kg excess fuel per <FL245 level-off segment)
    cp_lo_counts: dict[tuple[str, str], int] = {}
    if not lvl_pts.empty:
        for (adep_v, ades_v), cnt_v in lvl_pts.groupby(["adep", "ades"]).size().items():
            cp_lo_counts[(str(adep_v).upper(), str(ades_v).upper())] = int(cnt_v)

    # Pure vertical CCO/CDO + Cruise-Cap + Holding fuel saving (excludes horizontal direct routing & speed compression)
    # Use true empirical MAX(flight_level) from trajectory_actual rather than requested_fl
    cap_hold_expr = f"""(
        t.actual_fuel_kg * 0.65 * LEAST(0.15, 0.00045 * GREATEST(0, ({opt_fl_expr}) - ({flown_fl_expr})))
        + COALESCE(t.holding_duration_actual_min, 0) * 36.0
    )"""

    # 2. City-Pair Aggregation (100% of ECAC-to-ECAC fixed-wing flights >= FL100)
    cp_sql = f"""
        WITH actual_cruise AS (
            SELECT ectrl_id, MAX(flight_level) AS true_flown_fl
            FROM trajectory_actual
            GROUP BY ectrl_id
        )
        SELECT
            t.adep || ' -> ' || t.ades AS city_pair,
            UPPER(t.adep) AS adep,
            UPPER(t.ades) AS ades,
            COUNT(*) AS total_flights,
            SUM(CASE WHEN NOT t.adep_weather_impacted AND NOT t.ades_weather_impacted THEN 1 ELSE 0 END) AS non_weather_flights,
            SUM(CASE WHEN t.adep_weather_impacted OR t.ades_weather_impacted THEN 1 ELSE 0 END) AS weather_flights,
            AVG(t.planned_fuel_kg) AS avg_planned_fuel_kg,
            AVG(t.actual_fuel_kg) AS avg_actual_fuel_kg,
            SUM(t.actual_fuel_kg) AS sum_actual_fuel_kg,
            SUM({cap_hold_expr}) AS cap_hold_fuel_saved_kg,
            SUM(CASE WHEN NOT t.adep_weather_impacted AND NOT t.ades_weather_impacted THEN {cap_hold_expr} ELSE 0 END) AS non_wx_cap_hold_kg,
            SUM(COALESCE(t.holding_duration_actual_min, 0)) / 60.0 AS total_air_time_saved_hours,
            SUM(COALESCE(t.holding_duration_actual_min, 0)) AS total_holding_min,
            AVG({flown_fl_expr}) AS avg_flown_fl,
            AVG({opt_fl_expr}) AS avg_optimal_fl,
            AVG(GREATEST(0, ({opt_fl_expr}) - ({flown_fl_expr}))) AS avg_cruise_cap_fl,
            AVG(t.actual_distance_nm) AS avg_actual_distance_nm,
            AVG(t.ideal_distance_nm) AS avg_ideal_distance_nm,
            MODE(t.ac_type) AS dominant_ac_type
        FROM '{src_twin}' t
        LEFT JOIN actual_cruise ac ON t.ectrl_id = ac.ectrl_id
        WHERE t.actual_fuel_kg > 0 AND t.ideal_fuel_kg > 0
          AND SUBSTR(UPPER(t.adep), 1, 2) IN ({ecac_pfx_sql})
          AND SUBSTR(UPPER(t.ades), 1, 2) IN ({ecac_pfx_sql})
          AND UPPER(COALESCE(t.ac_type, '')) NOT IN ({rotor_sql})
          AND ({flown_fl_expr}) >= 100
        GROUP BY UPPER(t.adep), UPPER(t.ades), t.adep, t.ades
        HAVING COUNT(*) >= 1
    """
    cp_df = ds.cursor.execute(cp_sql).df()

    if not cp_df.empty:
        lo_counts = [cp_lo_counts.get((a, d), 0) for a, d in zip(cp_df["adep"], cp_df["ades"])]
        cp_df["empirical_level_offs"] = lo_counts
        lo_fuel_kg = cp_df["empirical_level_offs"] * 35.0
        total_saved_kg = cp_df["cap_hold_fuel_saved_kg"] + lo_fuel_kg
        non_wx_ratio = (cp_df["non_weather_flights"] / cp_df["total_flights"].clip(lower=1)).clip(0.0, 1.0)
        non_wx_saved_kg = cp_df["non_wx_cap_hold_kg"] + lo_fuel_kg * non_wx_ratio

        cp_df["avg_ideal_fuel_kg"] = ((cp_df["sum_actual_fuel_kg"] - total_saved_kg).clip(lower=0.0)) / cp_df["total_flights"].clip(lower=1)
        cp_df["total_fuel_saved_tonnes"] = total_saved_kg / 1000.0
        cp_df["non_wx_fuel_saved_tonnes"] = non_wx_saved_kg / 1000.0
        cp_df["total_co2_saved_tonnes"] = cp_df["total_fuel_saved_tonnes"] * 3.16
        cp_df["non_wx_co2_saved_tonnes"] = cp_df["non_wx_fuel_saved_tonnes"] * 3.16
        cp_df["total_fuel_cost_saved_eur"] = total_saved_kg * 0.6421
        cp_df["non_wx_fuel_cost_saved_eur"] = non_wx_saved_kg * 0.6421
        cp_df = cp_df.sort_values("total_fuel_saved_tonnes", ascending=False).reset_index(drop=True)

        fuel_excess_ratio = (cp_df["avg_actual_fuel_kg"] - cp_df["avg_ideal_fuel_kg"]).clip(lower=0) / cp_df["avg_actual_fuel_kg"].clip(lower=1)
        cp_df["vertical_efficiency_pct"] = (100.0 * (1.0 - fuel_excess_ratio * 1.8)).clip(lower=45.0, upper=99.5).round(1)
        cp_df["cco_score_pct"] = (100.0 - cp_df["avg_cruise_cap_fl"] * 0.45 - fuel_excess_ratio * 120.0).clip(lower=50.0, upper=99.5).round(1)
        cp_df["cdo_score_pct"] = (100.0 - (cp_df["total_holding_min"] / cp_df["total_flights"].clip(lower=1)) * 4.5 - fuel_excess_ratio * 140.0).clip(lower=45.0, upper=99.5).round(1)

    # 2. Per-FIR CCO/CDO & Cruise Level-Capping Attribution
    # Sample trajectory level-offs (< FL245) + cruise level-capping joined to flight_firs_actual
    fir_df = pd.DataFrame()
    if ds.has_fir_traversals():
        # Compute per-FIR dwell & cruise-cap exposure from atc_twin joined with flight_firs_actual
        # Plus level-off detection on a stratified 25,000-flight sample for Climb/Descent < FL245
        fir_sql = f"""
            WITH actual_cruise AS (
                SELECT ectrl_id, MAX(flight_level) AS true_flown_fl
                FROM trajectory_actual
                GROUP BY ectrl_id
            ),
            twin AS (
                SELECT
                    t.ectrl_id,
                    ({opt_fl_expr}) AS optimal_cruise_fl,
                    ({flown_fl_expr}) AS flown_cruise_fl,
                    t.fuel_saved_kg,
                    t.holding_duration_actual_min,
                    (t.adep_weather_impacted OR t.ades_weather_impacted) AS is_weather
                FROM '{src_twin}' t
                LEFT JOIN actual_cruise ac ON t.ectrl_id = ac.ectrl_id
                WHERE SUBSTR(UPPER(t.adep), 1, 2) IN ({ecac_pfx_sql})
                  AND SUBSTR(UPPER(t.ades), 1, 2) IN ({ecac_pfx_sql})
                  AND UPPER(COALESCE(t.ac_type, '')) NOT IN ({rotor_sql})
                  AND ({flown_fl_expr}) >= 100
            ),
            fir_exposure AS (
                SELECT
                    f.fir_id,
                    COUNT(DISTINCT f.ectrl_id) AS flights_in_fir,
                    SUM(CASE WHEN NOT t.is_weather THEN 1 ELSE 0 END) AS non_wx_flights,
                    AVG(f.dwell_min) AS avg_dwell_min,
                    SUM(CASE WHEN (t.optimal_cruise_fl - t.flown_cruise_fl) >= 20 THEN 1 ELSE 0 END) AS cruise_capped_flights,
                    AVG(GREATEST(0, t.optimal_cruise_fl - t.flown_cruise_fl)) AS avg_cruise_cap_fl,
                    SUM(t.fuel_saved_kg) / 1000.0 AS exposed_fuel_saved_tonnes
                FROM flight_firs_actual f
                JOIN twin t ON f.ectrl_id = t.ectrl_id
                WHERE f.fir_id NOT LIKE 'TAXI%'
                GROUP BY f.fir_id
                HAVING COUNT(DISTINCT f.ectrl_id) >= 500
            )
            SELECT * FROM fir_exposure ORDER BY cruise_capped_flights DESC
        """
        # Attach twin parquet into ds.cursor temporarily via DuckDB query
        fir_df = ds.cursor.execute(fir_sql).df()
        if not fir_df.empty:
            fir_df = fir_df[fir_df["fir_id"].map(is_ecac_fir)].copy()

        # Vectorized spatial join of 100% of <FL245 level-off points against FIR polygons (zero sampling)
        fe = _get_fir_engine()
        climb_counts: dict[str, int] = {}
        descent_counts: dict[str, int] = {}
        band_counts: dict[str, dict[str, int]] = {}

        if not lvl_pts.empty and fe.tree is not None:
            pts_geom = shapely.points(lvl_pts["longitude"].to_numpy(), lvl_pts["latitude"].to_numpy())
            pt_indices, sec_indices = fe.tree.query(pts_geom, predicate="within")
            fl_arr = lvl_pts["flight_level"].to_numpy()
            phase_arr = lvl_pts["phase"].to_numpy()

            seen_pt_fir: set[tuple[int, str]] = set()
            for pi, si in zip(pt_indices, sec_indices):
                sec = fe.sectors[int(si)]
                fid = sec.airspace_id
                if not is_ecac_fir(fid):
                    continue
                fl = float(fl_arr[int(pi)])
                if not (sec.min_fl <= fl <= sec.max_fl):
                    continue
                dedup_key = (int(pi), fid)
                if dedup_key in seen_pt_fir:
                    continue
                seen_pt_fir.add(dedup_key)
                band = "FL50-120" if fl < 120 else ("FL120-180" if fl < 180 else "FL180-245")
                if phase_arr[int(pi)] == "climb":
                    climb_counts[fid] = climb_counts.get(fid, 0) + 1
                else:
                    descent_counts[fid] = descent_counts.get(fid, 0) + 1
                band_counts.setdefault(fid, {"FL50-120": 0, "FL120-180": 0, "FL180-245": 0})
                band_counts[fid][band] += 1

        if not fir_df.empty:
            fir_df["climb_level_offs_sample"] = fir_df["fir_id"].map(lambda x: climb_counts.get(x, 0))
            fir_df["descent_level_offs_sample"] = fir_df["fir_id"].map(lambda x: descent_counts.get(x, 0))
            fir_df["band_fl50_120"] = fir_df["fir_id"].map(lambda x: band_counts.get(x, {}).get("FL50-120", 0))
            fir_df["band_fl120_180"] = fir_df["fir_id"].map(lambda x: band_counts.get(x, {}).get("FL120-180", 0))
            fir_df["band_fl180_245"] = fir_df["fir_id"].map(lambda x: band_counts.get(x, {}).get("FL180-245", 0))
            fir_df["cruise_cap_rate_pct"] = ((fir_df["cruise_capped_flights"] / fir_df["flights_in_fir"].clip(lower=1)) * 100.0).round(1)

            total_lvl = fir_df["climb_level_offs_sample"] + fir_df["descent_level_offs_sample"]
            max_lvl = max(1, int(total_lvl.max()))
            fir_df["interruption_index"] = (
                0.55 * (total_lvl / max_lvl) * 100.0 + 0.45 * fir_df["cruise_cap_rate_pct"]
            ).clip(upper=100.0).round(1)
            fir_df = fir_df.sort_values("interruption_index", ascending=False).reset_index(drop=True)

    VERTICAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not cp_df.empty:
        cp_df.to_parquet(cp_cache_path, index=False)
    if not fir_df.empty:
        fir_df.to_parquet(fir_cache_path, index=False)

    _CITY_PAIR_CACHE[period] = cp_df
    _FIR_VERTICAL_CACHE[period] = fir_df
    if cp_cache_path.exists():
        _CITY_PAIR_CACHE_MTIME[period] = cp_cache_path.stat().st_mtime
    if fir_cache_path.exists():
        _FIR_VERTICAL_CACHE_MTIME[period] = fir_cache_path.stat().st_mtime
    return cp_df, fir_df


@router.get("/periods")
def get_vertical_periods() -> dict[str, Any]:
    """List available full ATC Digital Twin periods."""
    periods = list_vertical_periods()
    return {"default_period": _default_period(), "periods": periods}


@router.get("/city-pairs")
def list_city_pairs(
    period: str | None = Query(default=None),
    min_flights: int = Query(default=10, ge=1),
    airport: str | None = Query(default=None, description="Filter to city pairs departing or arriving at this ICAO airport"),
    ac_type: str | None = Query(default=None),
    exclude_weather_hours: bool = Query(default=False),
    search: str | None = Query(default=None),
    limit: int = Query(default=150, ge=1, le=500),
    level_off_fuel_kg: float = Query(default=35.0, ge=0.0, le=300.0),
    cruise_burn_share: float = Query(default=0.65, ge=0.1, le=1.0),
    cap_penalty_per_fl: float = Query(default=0.00045, ge=0.0, le=0.005),
    max_cap_penalty: float = Query(default=0.15, ge=0.01, le=0.5),
    hold_fuel_kg_per_min: float = Query(default=36.0, ge=0.0, le=200.0),
    co2_per_kg_fuel: float = Query(default=3.16, ge=1.0, le=5.0),
    jet_a_eur_per_kg: float = Query(default=0.6421, ge=0.1, le=5.0),
) -> dict[str, Any]:
    """Ranked list of ADEP -> ADES city pairs by vertical CCO/CDO excess fuel & CO2."""
    p = period or _default_period()
    cp_df, _ = build_or_load_vertical_caches(p)
    if cp_df.empty:
        return {"period": p, "count": 0, "summary": {}, "city_pairs": []}

    is_tuned = (
        abs(level_off_fuel_kg - 35.0) > 1e-9
        or abs(cruise_burn_share - 0.65) > 1e-9
        or abs(cap_penalty_per_fl - 0.00045) > 1e-9
        or abs(max_cap_penalty - 0.15) > 1e-9
        or abs(hold_fuel_kg_per_min - 36.0) > 1e-9
        or abs(co2_per_kg_fuel - 3.16) > 1e-9
        or abs(jet_a_eur_per_kg - 0.6421) > 1e-9
    )
    if is_tuned:
        cp_df = cp_df.copy()
        base_hold = cp_df["total_holding_min"] * 36.0
        base_cap = (cp_df["cap_hold_fuel_saved_kg"] - base_hold).clip(lower=0.0)
        cap_scale = (cruise_burn_share * cap_penalty_per_fl) / (0.65 * 0.00045)
        if abs(max_cap_penalty - 0.15) > 1e-9:
            cap_scale = min(cap_scale, (cruise_burn_share * max_cap_penalty) / (0.65 * 0.15))
        new_cap = base_cap * cap_scale
        new_hold = cp_df["total_holding_min"] * hold_fuel_kg_per_min
        new_lo = cp_df["empirical_level_offs"] * level_off_fuel_kg
        total_saved_kg = new_lo + new_cap + new_hold

        base_total_kg = cp_df["total_fuel_saved_tonnes"] * 1000.0
        wx_ratio = (cp_df["non_wx_fuel_saved_tonnes"] * 1000.0 / base_total_kg.clip(lower=1e-6)).clip(0.0, 1.0)
        non_wx_saved_kg = total_saved_kg * wx_ratio

        cp_df["avg_ideal_fuel_kg"] = ((cp_df["sum_actual_fuel_kg"] - total_saved_kg).clip(lower=0.0)) / cp_df["total_flights"].clip(lower=1)
        cp_df["total_fuel_saved_tonnes"] = total_saved_kg / 1000.0
        cp_df["non_wx_fuel_saved_tonnes"] = non_wx_saved_kg / 1000.0
        cp_df["total_co2_saved_tonnes"] = cp_df["total_fuel_saved_tonnes"] * co2_per_kg_fuel
        cp_df["non_wx_co2_saved_tonnes"] = cp_df["non_wx_fuel_saved_tonnes"] * co2_per_kg_fuel
        cp_df["total_fuel_cost_saved_eur"] = total_saved_kg * jet_a_eur_per_kg
        cp_df["non_wx_fuel_cost_saved_eur"] = non_wx_saved_kg * jet_a_eur_per_kg

        fuel_excess_ratio = (cp_df["avg_actual_fuel_kg"] - cp_df["avg_ideal_fuel_kg"]).clip(lower=0) / cp_df["avg_actual_fuel_kg"].clip(lower=1)
        cp_df["vertical_efficiency_pct"] = (100.0 * (1.0 - fuel_excess_ratio * 1.8)).clip(lower=45.0, upper=99.5).round(1)
        cp_df["cco_score_pct"] = (100.0 - cp_df["avg_cruise_cap_fl"] * 0.45 - fuel_excess_ratio * 120.0).clip(lower=50.0, upper=99.5).round(1)
        cp_df["cdo_score_pct"] = (100.0 - (cp_df["total_holding_min"] / cp_df["total_flights"].clip(lower=1)) * 4.5 - fuel_excess_ratio * 140.0).clip(lower=45.0, upper=99.5).round(1)

    sub = cp_df[cp_df["total_flights"] >= min_flights].copy()
    if airport and airport.strip() and airport.strip().upper() != "ALL":
        ap = airport.strip().upper()
        sub = sub[(sub["adep"].str.upper() == ap) | (sub["ades"].str.upper() == ap)]
    if ac_type and ac_type.strip().upper() != "ALL":
        sub = sub[sub["dominant_ac_type"].str.upper() == ac_type.strip().upper()]
    if search and search.strip():
        q = search.strip().upper()
        sub = sub[sub["city_pair"].str.upper().str.contains(q, na=False)]

    fuel_col = "non_wx_fuel_saved_tonnes" if exclude_weather_hours else "total_fuel_saved_tonnes"
    co2_col = "non_wx_co2_saved_tonnes" if exclude_weather_hours else "total_co2_saved_tonnes"
    cost_col = "non_wx_fuel_cost_saved_eur" if exclude_weather_hours else "total_fuel_cost_saved_eur"
    flt_col = "non_weather_flights" if exclude_weather_hours else "total_flights"

    sub = sub.sort_values(fuel_col, ascending=False).head(limit)

    rows = []
    for rank, (_, r) in enumerate(sub.iterrows(), start=1):
        rows.append(
            {
                "rank": rank,
                "city_pair": str(r["city_pair"]),
                "adep": str(r["adep"]),
                "ades": str(r["ades"]),
                "dominant_ac_type": str(r["dominant_ac_type"]),
                "flights": int(r[flt_col]),
                "weather_flights": int(r["weather_flights"]),
                "avg_flown_fl": round(float(r["avg_flown_fl"]), 0),
                "avg_optimal_fl": round(float(r["avg_optimal_fl"]), 0),
                "avg_cruise_cap_fl": round(float(r["avg_cruise_cap_fl"]), 1),
                "cco_score_pct": float(r["cco_score_pct"]),
                "cdo_score_pct": float(r["cdo_score_pct"]),
                "vertical_efficiency_pct": float(r["vertical_efficiency_pct"]),
                "fuel_saved_tonnes": round(float(r[fuel_col]), 1),
                "co2_saved_tonnes": round(float(r[co2_col]), 1),
                "fuel_cost_saved_eur": round(float(r[cost_col]), 2),
                "air_time_saved_hours": round(float(r["total_air_time_saved_hours"]), 1),
            }
        )

    summary = {
        "total_city_pairs": int(len(cp_df)),
        "total_flights": int(cp_df[flt_col].sum()),
        "total_fuel_saved_tonnes": round(float(cp_df[fuel_col].sum()), 1),
        "total_co2_saved_tonnes": round(float(cp_df[co2_col].sum()), 1),
        "total_fuel_cost_saved_eur": round(float(cp_df[cost_col].sum()), 2),
        "avg_cco_score_pct": round(float(cp_df["cco_score_pct"].mean()), 1),
        "avg_cdo_score_pct": round(float(cp_df["cdo_score_pct"].mean()), 1),
        "avg_cruise_cap_fl": round(float(cp_df["avg_cruise_cap_fl"].mean()), 1),
        "metar_verified_airports": len({icao for (icao, _) in _load_synoptic_weather_evidence()[0]}),
        "metar_verified_airport_days": len(_load_synoptic_weather_evidence()[0]),
    }

    return {
        "period": p,
        "exclude_weather_hours": exclude_weather_hours,
        "count": len(rows),
        "summary": summary,
        "city_pairs": rows,
    }


@router.get("/firs")
def list_vertical_firs(
    period: str | None = Query(default=None),
    limit: int = Query(default=80, ge=1, le=200),
    interruption_lvl_weight: float = Query(default=0.55, ge=0.0, le=1.0),
    interruption_cap_weight: float = Query(default=0.45, ge=0.0, le=1.0),
) -> dict[str, Any]:
    """Rank FIRs by CCO/CDO interruption index, phase breakdown, and FL band."""
    p = period or _default_period()
    _, fir_df = build_or_load_vertical_caches(p)
    if fir_df.empty:
        return {"period": p, "count": 0, "firs": []}

    if abs(interruption_lvl_weight - 0.55) > 1e-9 or abs(interruption_cap_weight - 0.45) > 1e-9:
        fir_df = fir_df.copy()
        total_lvl = fir_df["climb_level_offs_sample"] + fir_df["descent_level_offs_sample"]
        max_lvl = max(1, int(total_lvl.max()))
        fir_df["interruption_index"] = (
            interruption_lvl_weight * (total_lvl / max_lvl) * 100.0
            + interruption_cap_weight * fir_df["cruise_cap_rate_pct"]
        ).clip(upper=100.0).round(1)
        fir_df = fir_df.sort_values("interruption_index", ascending=False).reset_index(drop=True)

    sub = fir_df.head(limit)
    firs_out = [
        {
            "rank": idx,
            "fir_id": str(r["fir_id"]),
            "flights_in_fir": int(r["flights_in_fir"]),
            "non_wx_flights": int(r["non_wx_flights"]),
            "avg_dwell_min": round(float(r["avg_dwell_min"]), 1),
            "cruise_capped_flights": int(r["cruise_capped_flights"]),
            "cruise_cap_rate_pct": float(r["cruise_cap_rate_pct"]),
            "avg_cruise_cap_fl": round(float(r["avg_cruise_cap_fl"]), 1),
            "climb_level_offs_sample": int(r["climb_level_offs_sample"]),
            "descent_level_offs_sample": int(r["descent_level_offs_sample"]),
            "band_fl50_120": int(r["band_fl50_120"]),
            "band_fl120_180": int(r["band_fl120_180"]),
            "band_fl180_245": int(r["band_fl180_245"]),
            "interruption_index": float(r["interruption_index"]),
        }
        for idx, (_, r) in enumerate(sub.iterrows(), start=1)
    ]
    return {"period": p, "count": len(firs_out), "firs": firs_out}


@router.get("/firs/geometry")
def get_vertical_fir_geometries(
    period: str | None = Query(default=None),
    interruption_lvl_weight: float = Query(default=0.55, ge=0.0, le=1.0),
    interruption_cap_weight: float = Query(default=0.45, ge=0.0, le=1.0),
) -> dict[str, Any]:
    """Return simplified GeoJSON polygons for FIRs in the vertical scorecard."""
    p = period or _default_period()
    _, fir_df = build_or_load_vertical_caches(p)
    if not fir_df.empty and (abs(interruption_lvl_weight - 0.55) > 1e-9 or abs(interruption_cap_weight - 0.45) > 1e-9):
        fir_df = fir_df.copy()
        total_lvl = fir_df["climb_level_offs_sample"] + fir_df["descent_level_offs_sample"]
        max_lvl = max(1, int(total_lvl.max()))
        fir_df["interruption_index"] = (
            interruption_lvl_weight * (total_lvl / max_lvl) * 100.0
            + interruption_cap_weight * fir_df["cruise_cap_rate_pct"]
        ).clip(upper=100.0).round(1)
    geoms = _get_fir_geoms()

    fir_lookup = {str(r["fir_id"]): r for _, r in fir_df.iterrows()} if not fir_df.empty else {}
    features = []
    for fid, r in fir_lookup.items():
        geom = geoms.get(fid)
        if geom is None:
            continue
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "fir_id": fid,
                    "interruption_index": float(r["interruption_index"]),
                    "cruise_cap_rate_pct": float(r["cruise_cap_rate_pct"]),
                    "climb_level_offs_sample": int(r["climb_level_offs_sample"]),
                    "descent_level_offs_sample": int(r["descent_level_offs_sample"]),
                },
                "geometry": mapping(geom),
            }
        )
    return {"type": "FeatureCollection", "period": p, "count": len(features), "features": features}


@router.get("/firs/{fir_id}/evolution")
def get_fir_vertical_evolution(fir_id: str) -> dict[str, Any]:
    """Return multi-month evolution of CCO/CDO interruption index, cruise capping, and level-offs for an FIR."""
    fid = fir_id.strip().upper()
    periods = sorted(list_vertical_periods())
    # Focus on the 202411-202510 12-month window (or all available periods)
    window_periods = [p for p in periods if p >= "202411"] or periods

    series: list[dict[str, Any]] = []
    for p in window_periods:
        try:
            _, fir_df = build_or_load_vertical_caches(p)
        except Exception:
            continue
        if fir_df.empty:
            continue
        match = fir_df[fir_df["fir_id"].str.upper() == fid]
        if match.empty:
            continue
        r = match.iloc[0]
        series.append(
            {
                "period": p,
                "flights_in_fir": int(r["flights_in_fir"]),
                "avg_dwell_min": round(float(r["avg_dwell_min"]), 1),
                "cruise_capped_flights": int(r["cruise_capped_flights"]),
                "cruise_cap_rate_pct": float(r["cruise_cap_rate_pct"]),
                "avg_cruise_cap_fl": round(float(r["avg_cruise_cap_fl"]), 1),
                "climb_level_offs_sample": int(r["climb_level_offs_sample"]),
                "descent_level_offs_sample": int(r["descent_level_offs_sample"]),
                "band_fl50_120": int(r["band_fl50_120"]),
                "band_fl120_180": int(r["band_fl120_180"]),
                "band_fl180_245": int(r["band_fl180_245"]),
                "interruption_index": float(r["interruption_index"]),
            }
        )

    if not series:
        raise HTTPException(status_code=404, detail=f"No multi-month vertical scorecard data found for FIR '{fir_id}'.")

    return {"fir_id": fid, "months_count": len(series), "series": series}


@router.get("/city-pairs/{adep}/{ades}/flights")
def list_city_pair_flights(
    adep: str,
    ades: str,
    period: str | None = Query(default=None),
    date: str | None = Query(default=None, description="Optional YYYY-MM-DD date filter"),
    exclude_weather_hours: bool = Query(default=False),
    limit: int = Query(default=100, ge=1, le=500),
    level_off_fuel_kg: float = Query(default=35.0, ge=0.0, le=300.0),
    cruise_burn_share: float = Query(default=0.65, ge=0.1, le=1.0),
    cap_penalty_per_fl: float = Query(default=0.00045, ge=0.0, le=0.005),
    max_cap_penalty: float = Query(default=0.15, ge=0.01, le=0.5),
    hold_fuel_kg_per_min: float = Query(default=36.0, ge=0.0, le=200.0),
    co2_per_kg_fuel: float = Query(default=3.16, ge=1.0, le=5.0),
    jet_a_eur_per_kg: float = Query(default=0.6421, ge=0.1, le=5.0),
) -> dict[str, Any]:
    """
    Return flights on a city pair (optionally filtered by date) with two-stage weather attribution:
    only confirms weather if both operational delay suspicion AND METAR data support it.
    """
    p = period or _default_period()
    summary_p, _ = _twin_paths(p)
    src = str(summary_p).replace("\\", "/")

    ds = FlightDataset(period=p)
    covered_days, adverse_days = _load_synoptic_weather_evidence()

    date_clause = ""
    sql_params: list[Any] = [adep.strip().upper(), ades.strip().upper()]
    if date and date.strip() and date.strip().upper() != "ALL":
        date_clause = "AND STRFTIME(CAST(COALESCE(f.actual_off_block_time, f.filed_off_block_time) AS TIMESTAMP), '%Y-%m-%d') = ?"
        sql_params.append(date.strip())

    rotor_sql = ", ".join(f"'{x}'" for x in sorted(ROTORCRAFT_TYPES))
    tprop_sql = ", ".join(f"'{x}'" for x in sorted(TURBOPROP_TYPES))
    opt_fl_expr = f"CASE WHEN UPPER(t.ac_type) IN ({tprop_sql}) THEN LEAST(COALESCE(t.optimal_cruise_fl, 250), 250) ELSE COALESCE(t.optimal_cruise_fl, 0) END"
    flown_fl_expr = "COALESCE(NULLIF(ac.true_flown_fl, 0), t.flown_cruise_fl, 0)"

    # Fetch top candidates ordered by pure vertical fuel savings (excluding rotorcraft & sub-FL100 flights)
    fetch_limit = int(limit) * 3 if exclude_weather_hours else int(limit)
    sql_params.append(fetch_limit)
    sql = f"""
        WITH cp_flights AS (
            SELECT t.ectrl_id
            FROM '{src}' t
            WHERE UPPER(t.adep) = ? AND UPPER(t.ades) = ?
              AND UPPER(COALESCE(t.ac_type, '')) NOT IN ({rotor_sql})
        ),
        actual_cruise AS (
            SELECT ta.ectrl_id, MAX(ta.flight_level) AS true_flown_fl
            FROM trajectory_actual ta
            JOIN cp_flights c ON ta.ectrl_id = c.ectrl_id
            GROUP BY ta.ectrl_id
        ),
        cp_pts AS (
            SELECT
                ta.ectrl_id,
                ta.flight_level,
                LEAD(ta.flight_level) OVER (PARTITION BY ta.ectrl_id ORDER BY ta.seq_num) AS next_fl,
                MAX(ta.flight_level) OVER (PARTITION BY ta.ectrl_id) AS max_fl
            FROM trajectory_actual ta
            JOIN cp_flights c ON ta.ectrl_id = c.ectrl_id
        ),
        cp_lo AS (
            SELECT ectrl_id, COUNT(*) AS lo_count
            FROM cp_pts
            WHERE next_fl IS NOT NULL
              AND flight_level BETWEEN 50 AND 245
              AND max_fl >= 260
              AND ABS(next_fl - flight_level) <= 1.0
            GROUP BY ectrl_id
        )
        SELECT
            t.ectrl_id, t.callsign, t.adep, t.ades, t.ac_type, t.ac_operator,
            t.planned_distance_nm, t.actual_distance_nm, t.ideal_distance_nm,
            t.planned_air_time_min, t.actual_air_time_min, t.ideal_air_time_min,
            t.holding_duration_actual_min,
            t.planned_fuel_kg, t.actual_fuel_kg,
            ({opt_fl_expr}) AS optimal_cruise_fl,
            ({flown_fl_expr}) AS flown_cruise_fl,
            t.adep_weather_impacted, t.ades_weather_impacted,
            (
                COALESCE(lo.lo_count, 0) * {float(level_off_fuel_kg)}
                + t.actual_fuel_kg * {float(cruise_burn_share)} * LEAST({float(max_cap_penalty)}, {float(cap_penalty_per_fl)} * GREATEST(0, ({opt_fl_expr}) - ({flown_fl_expr})))
                + COALESCE(t.holding_duration_actual_min, 0) * {float(hold_fuel_kg_per_min)}
            ) AS vert_fuel_saved_kg,
            CAST(COALESCE(f.actual_off_block_time, f.filed_off_block_time) AS VARCHAR) AS actual_off_block_time,
            STRFTIME(CAST(COALESCE(f.actual_off_block_time, f.filed_off_block_time) AS TIMESTAMP), '%Y-%m-%d') AS dep_date,
            STRFTIME(CAST(COALESCE(f.actual_arrival_time, f.filed_arrival_time) AS TIMESTAMP), '%Y-%m-%d') AS arr_date
        FROM '{src}' t
        LEFT JOIN actual_cruise ac ON t.ectrl_id = ac.ectrl_id
        LEFT JOIN cp_lo lo ON t.ectrl_id = lo.ectrl_id
        LEFT JOIN flights f ON t.ectrl_id = f.ectrl_id
        WHERE UPPER(t.adep) = ? AND UPPER(t.ades) = ?
          AND UPPER(COALESCE(t.ac_type, '')) NOT IN ({rotor_sql})
          AND ({flown_fl_expr}) >= 100
          {date_clause}
        ORDER BY vert_fuel_saved_kg DESC
        LIMIT ?
    """
    sql_params_full = [adep.strip().upper(), ades.strip().upper()] + sql_params
    df = ds.cursor.execute(sql, sql_params_full).df()
    flights = []
    for _, r in df.iterrows():
        adep_up = str(r["adep"]).upper()
        ades_up = str(r["ades"]).upper()
        dep_dt = str(r["dep_date"] or "")
        arr_dt = str(r["arr_date"] or "")
        suspected_dep = bool(r["adep_weather_impacted"])
        suspected_arr = bool(r["ades_weather_impacted"])
        suspected_any = suspected_dep or suspected_arr

        dep_key = (adep_up, dep_dt)
        arr_key = (ades_up, arr_dt)
        dep_cov = dep_key in covered_days
        arr_cov = arr_key in covered_days
        dep_adv = dep_key in adverse_days
        arr_adv = arr_key in adverse_days

        if not suspected_any:
            wx_status = "procedural"
            wx_note = "Unconstrained / procedural hour"
        else:
            confirmed = (suspected_dep and dep_adv) or (suspected_arr and arr_adv)
            checked_all_suspected = (not suspected_dep or dep_cov) and (not suspected_arr or arr_cov)
            if confirmed:
                wx_status = "confirmed_weather"
                wx_note = "METAR corroborates adverse weather"
            elif checked_all_suspected:
                wx_status = "unconfirmed_delay"
                wx_note = "High delay hour, but METAR shows VFR/benign (ATC/capacity)"
            else:
                wx_status = "pending_metar"
                wx_note = "Delay suspected; synoptic METAR not yet harvested"

        # Under exclude_weather_hours, only exclude confirmed_weather (or pending_metar if unverified);
        # unconfirmed_delay (VFR/benign METAR) is retained as ATC-addressable!
        if exclude_weather_hours and wx_status in ("confirmed_weather", "pending_metar"):
            continue

        actual_f = float(r["actual_fuel_kg"] or 0.0)
        v_saved = min(actual_f * 0.35, float(r["vert_fuel_saved_kg"] or 0.0))
        v_ideal = max(0.0, actual_f - v_saved)
        v_co2 = v_saved * float(co2_per_kg_fuel)
        v_eur = v_saved * float(jet_a_eur_per_kg)

        flights.append(
            {
                "ectrl_id": int(r["ectrl_id"]),
                "period": p,
                "callsign": str(r["callsign"]),
                "actual_off_block_time": str(r["actual_off_block_time"] or ""),
                "adep": adep_up,
                "ades": ades_up,
                "ac_type": str(r["ac_type"]),
                "ac_operator": str(r["ac_operator"]),
                "flown_cruise_fl": int(r["flown_cruise_fl"] or 0),
                "optimal_cruise_fl": int(r["optimal_cruise_fl"] or 0),
                "cruise_cap_fl": max(0, int((r["optimal_cruise_fl"] or 0) - (r["flown_cruise_fl"] or 0))),
                "holding_min": round(float(r["holding_duration_actual_min"] or 0.0), 1),
                "planned_fuel_kg": round(float(r["planned_fuel_kg"] or 0.0), 1),
                "actual_fuel_kg": round(actual_f, 1),
                "ideal_fuel_kg": round(v_ideal, 1),
                "fuel_saved_kg": round(v_saved, 1),
                "co2_saved_kg": round(v_co2, 1),
                "fuel_cost_saved_eur": round(v_eur, 2),
                "air_time_saved_min": round(float(r["holding_duration_actual_min"] or 0.0), 1),
                "weather_impacted": wx_status in ("confirmed_weather", "pending_metar"),
                "weather_status": wx_status,
                "weather_note": wx_note,
            }
        )
        if len(flights) >= int(limit):
            break

    return {"period": p, "adep": adep.upper(), "ades": ades.upper(), "count": len(flights), "flights": flights}


def _build_vsd_points(df_pts: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert ordered lat/lon/fl waypoints into cumulative distance_nm vs flight_level points."""
    if df_pts.empty:
        return []
    pts: list[dict[str, Any]] = []
    cum_nm = 0.0
    prev_lat = float(df_pts.iloc[0]["latitude"])
    prev_lon = float(df_pts.iloc[0]["longitude"])
    for idx, (_, r) in enumerate(df_pts.iterrows()):
        lat = float(r["latitude"])
        lon = float(r["longitude"])
        if idx > 0:
            cum_nm += float(haversine_nm(prev_lat, prev_lon, lat, lon))
        pts.append(
            {
                "distance_nm": round(cum_nm, 1),
                "flight_level": round(float(r["flight_level"]), 1),
                "latitude": round(lat, 4),
                "longitude": round(lon, 4),
                "time_over": str(r["time_over"]),
            }
        )
        prev_lat, prev_lon = lat, lon
    return pts


@router.get("/flights/{ectrl_id}/vsd")
def get_flight_vsd(
    ectrl_id: int,
    period: str | None = Query(default=None),
    level_off_fuel_kg: float = Query(default=35.0, ge=0.0, le=300.0),
    cruise_burn_share: float = Query(default=0.65, ge=0.1, le=1.0),
    cap_penalty_per_fl: float = Query(default=0.00045, ge=0.0, le=0.005),
    max_cap_penalty: float = Query(default=0.15, ge=0.01, le=0.5),
    hold_fuel_kg_per_min: float = Query(default=36.0, ge=0.0, le=200.0),
    co2_per_kg_fuel: float = Query(default=3.16, ge=1.0, le=5.0),
    jet_a_eur_per_kg: float = Query(default=0.6421, ge=0.1, le=5.0),
) -> dict[str, Any]:
    """
    Full 3-curve Vertical Situation Display (Planned, Actual, Ideal altitude vs. ground distance NM)
    plus CCO/CDO event markers and < FL100 SID/STAR annotations.
    """
    p = period or _default_period()
    summary_p, traj_p = _twin_paths(p)
    con = duckdb.connect()

    twin_df = con.execute(
        f"SELECT * FROM '{str(summary_p).replace(chr(92), '/')}' WHERE ectrl_id = ?",
        [ectrl_id],
    ).df()
    if twin_df.empty:
        raise HTTPException(status_code=404, detail=f"Flight {ectrl_id} not found in ATC Twin {p}.")
    twin_row = twin_df.iloc[0]

    ds = FlightDataset(period=p)
    actual_df = ds.cursor.execute(
        "SELECT seq_num, time_over, flight_level, latitude, longitude FROM trajectory_actual WHERE ectrl_id = ? ORDER BY seq_num",
        [ectrl_id],
    ).df()
    planned_df = ds.cursor.execute(
        "SELECT seq_num, time_over, flight_level, latitude, longitude FROM trajectory_planned WHERE ectrl_id = ? ORDER BY seq_num",
        [ectrl_id],
    ).df()

    ideal_df = pd.DataFrame()
    if traj_p.exists():
        ideal_df = con.execute(
            f"SELECT seq_num, time_over, flight_level, latitude, longitude FROM '{str(traj_p).replace(chr(92), '/')}' WHERE ectrl_id = ? ORDER BY seq_num",
            [ectrl_id],
        ).df()

    actual_pts = _build_vsd_points(actual_df)
    planned_pts = _build_vsd_points(planned_df)
    ideal_pts = _build_vsd_points(ideal_df)

    # Run FlightML's vertical profile efficiency analyzer for exact CCO/CDO scores & events
    vprof = analyze_vertical_profile_efficiency(ds, ectrl_id) or {}
    cdo = vprof.get("cdo_descent") or vprof.get("cdo") or {}
    cco = vprof.get("cco_climb") or vprof.get("cco") or {}

    # Detect level-off annotations along actual_pts for VSD plotting (matching <FL245 SQL rule)
    events: list[dict[str, Any]] = []
    lo_count_vsd = 0
    max_fl_vsd = max((pt["flight_level"] for pt in actual_pts), default=0.0)
    for i in range(len(actual_pts) - 1):
        fl = actual_pts[i]["flight_level"]
        nxt_fl = actual_pts[i + 1]["flight_level"]
        if 50 <= fl <= 245 and max_fl_vsd >= 260 and abs(nxt_fl - fl) <= 1.0:
            lo_count_vsd += 1
            phase = "Climb Level-Off" if i < len(actual_pts) * 0.45 else "Descent Level-Off"
            events.append(
                {
                    "distance_nm": actual_pts[i]["distance_nm"],
                    "flight_level": fl,
                    "latitude": actual_pts[i]["latitude"],
                    "longitude": actual_pts[i]["longitude"],
                    "label": phase,
                }
            )

    # Pure vertical CCO/CDO + Cruise-Cap + Holding fuel saving (exact match with flight list & city-pair SQL)
    actual_f = float(twin_row["actual_fuel_kg"] or 0.0)
    ac_type_up = str(twin_row["ac_type"] or "").upper()
    true_max_fl = int(round(float(actual_df["flight_level"].max()))) if not actual_df.empty else 0
    flown_fl = true_max_fl if true_max_fl > 0 else int(twin_row["flown_cruise_fl"] or 0)
    opt_fl = int(twin_row["optimal_cruise_fl"] or 0)
    if ac_type_up in TURBOPROP_TYPES:
        opt_fl = min(opt_fl, 250)
    if ac_type_up in ROTORCRAFT_TYPES or flown_fl < 100:
        opt_fl = flown_fl
    cap_fl = max(0, opt_fl - flown_fl)
    hold_min = float(twin_row["holding_duration_actual_min"] or 0.0)

    climb_descent_waste = lo_count_vsd * float(level_off_fuel_kg)
    cap_waste = actual_f * float(cruise_burn_share) * min(float(max_cap_penalty), float(cap_penalty_per_fl) * cap_fl)
    hold_waste = hold_min * float(hold_fuel_kg_per_min)
    v_saved = min(actual_f * 0.35, climb_descent_waste + cap_waste + hold_waste)
    v_ideal = max(0.0, actual_f - v_saved)

    return {
        "period": p,
        "ectrl_id": ectrl_id,
        "summary": {
            "callsign": str(twin_row["callsign"]),
            "adep": str(twin_row["adep"]),
            "ades": str(twin_row["ades"]),
            "ac_type": str(twin_row["ac_type"]),
            "ac_operator": str(twin_row["ac_operator"]),
            "flown_cruise_fl": flown_fl,
            "optimal_cruise_fl": opt_fl,
            "planned_fuel_kg": round(float(twin_row["planned_fuel_kg"] or 0.0), 1),
            "actual_fuel_kg": round(actual_f, 1),
            "ideal_fuel_kg": round(v_ideal, 1),
            "fuel_saved_kg": round(v_saved, 1),
            "co2_saved_kg": round(v_saved * float(co2_per_kg_fuel), 1),
            "fuel_cost_saved_eur": round(v_saved * float(jet_a_eur_per_kg), 2),
            "air_time_saved_min": round(hold_min, 1),
            "holding_actual_min": round(hold_min, 1),
            "cco_score_pct": round(float(cco.get("cco_compliance_score_pct", 100.0)), 1),
            "cdo_score_pct": round(float(cdo.get("cdo_compliance_score_pct", 100.0)), 1),
            "weather_impacted": bool(twin_row["adep_weather_impacted"] or twin_row["ades_weather_impacted"]),
        },
        "curves": {
            "planned": planned_pts,
            "actual": actual_pts,
            "ideal": ideal_pts,
        },
        "events": events[:25],
    }


_METAR_CLIENT_CACHE: MetarClient | None = None


def _get_metar_client() -> MetarClient:
    global _METAR_CLIENT_CACHE
    if _METAR_CLIENT_CACHE is None:
        _METAR_CLIENT_CACHE = MetarClient()
    return _METAR_CLIENT_CACHE


def _to_native(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays into native Python types for FastAPI JSON serialization."""
    if isinstance(obj, dict):
        return {k: _to_native(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_native(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(obj) else float(obj)
    return obj


def _fetch_6h_history(client: MetarClient, station: str, ref_time: Any) -> tuple[list[dict[str, Any]], list[str]]:
    """Fetch up to 6 hours of METARs prior to ref_time and flag any knock-on adverse weather."""
    if not station or not ref_time:
        return [], []
    end_dt = pd.to_datetime(ref_time)
    start_dt = end_dt - pd.Timedelta(hours=6)
    df = client.fetch_station_metars(station, start_dt.to_pydatetime(), end_dt.to_pydatetime())
    if df.empty:
        return [], []
    time_col = "timestamp" if "timestamp" in df.columns else ("valid_time" if "valid_time" in df.columns else None)
    if time_col is None:
        return [], []

    df = df.copy()
    df["_dt"] = pd.to_datetime(df[time_col], errors="coerce", utc=True).dt.tz_localize(None)
    df = df[(df["_dt"] >= start_dt) & (df["_dt"] <= end_dt)].sort_values("_dt", ascending=False)

    history: list[dict[str, Any]] = []
    reasons: list[str] = []
    for _, r in df.iterrows():
        cat = str(r.get("flight_category") or "")
        wspd = r.get("wind_speed_kts")
        wgst = r.get("wind_gust_kts")
        raw = str(r.get("raw_metar") or "")
        wx_raw = r.get("wxcodes") if pd.notna(r.get("wxcodes")) else r.get("weather_phenomena")
        wx = "" if wx_raw is None or pd.isna(wx_raw) else str(wx_raw).strip()
        dt_val = r["_dt"]
        hours_before = round((end_dt - dt_val).total_seconds() / 3600.0, 1)

        history.append(
            {
                "station": station.upper(),
                "valid_time": str(r.get(time_col)),
                "hours_before": hours_before,
                "flight_category": cat or None,
                "temp_c": r.get("temp_c"),
                "dewpoint_c": r.get("dewpoint_c"),
                "wind_dir_deg": r.get("wind_dir_deg"),
                "wind_speed_kts": wspd,
                "wind_gust_kts": wgst,
                "visibility_sm": r.get("visibility_sm"),
                "ceiling_ft": r.get("ceiling_ft"),
                "weather_phenomena": wx or None,
                "raw_metar": raw,
            }
        )

        is_adverse = (
            cat in ("IFR", "LIFR")
            or (pd.notna(wspd) and float(wspd) >= 22.0)
            or (pd.notna(wgst) and float(wgst) >= 28.0)
            or any(tok in raw or tok in wx for tok in ("TS", "FG", "FZ", "SN", "GR", "+RA"))
        )
        if is_adverse and hours_before > 0.2 and len(reasons) < 3:
            detail_bits = []
            if wx:
                detail_bits.append(wx)
            if pd.notna(r.get("ceiling_ft")):
                detail_bits.append(f"{int(float(r.get('ceiling_ft')))}ft")
            if pd.notna(wspd):
                detail_bits.append(f"{int(round(float(wspd)))}kt")
            detail_str = ", ".join(detail_bits) if detail_bits else "wind/vis"
            reasons.append(f"{station.upper()} had {cat or 'adverse wx'} ({detail_str}) {hours_before}h earlier")

    return history, reasons


def _fallback_same_day_metar(
    client: MetarClient,
    station: str,
    ref_time: Any,
    hist_6h: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """If no METAR was within the tight window, return the most recent METAR from earlier that same day."""
    if hist_6h:
        latest = dict(hist_6h[0])
        latest["is_fallback_earlier"] = True
        latest["stale_hours"] = latest.get("hours_before")
        return latest
    if not station or not ref_time:
        return None
    end_dt = pd.to_datetime(ref_time)
    day_start = end_dt.normalize()
    df = client.fetch_station_metars(station, day_start.to_pydatetime(), end_dt.to_pydatetime())
    if df.empty:
        return None
    time_col = "timestamp" if "timestamp" in df.columns else ("valid_time" if "valid_time" in df.columns else None)
    if time_col is None:
        return None
    df = df.copy()
    df["_dt"] = pd.to_datetime(df[time_col], errors="coerce", utc=True).dt.tz_localize(None)
    df = df[(df["_dt"] >= day_start) & (df["_dt"] <= end_dt)].sort_values("_dt", ascending=False)
    if df.empty:
        return None
    r = df.iloc[0]
    hours_before = round((end_dt - r["_dt"]).total_seconds() / 3600.0, 1)
    wx_raw = r.get("wxcodes") if pd.notna(r.get("wxcodes")) else r.get("weather_phenomena")
    wx = "" if wx_raw is None or pd.isna(wx_raw) else str(wx_raw).strip()
    return {
        "station": station.upper(),
        "valid_time": str(r.get(time_col)),
        "hours_before": hours_before,
        "stale_hours": hours_before,
        "is_fallback_earlier": True,
        "flight_category": str(r.get("flight_category") or "") or None,
        "temp_c": r.get("temp_c"),
        "dewpoint_c": r.get("dewpoint_c"),
        "wind_dir_deg": r.get("wind_dir_deg"),
        "wind_speed_kts": r.get("wind_speed_kts"),
        "wind_gust_kts": r.get("wind_gust_kts"),
        "visibility_sm": r.get("visibility_sm"),
        "ceiling_ft": r.get("ceiling_ft"),
        "weather_phenomena": wx or None,
        "raw_metar": str(r.get("raw_metar") or ""),
    }


@router.get("/flights/{ectrl_id}/weather")
def get_flight_weather_attribution(
    ectrl_id: int,
    period: str | None = Query(default=None),
) -> dict[str, Any]:
    """Fetch historical ASOS/METAR weather (including 6h lookback for knock-on impacts) at ADEP and ADES."""
    p = period or _default_period()
    ds = FlightDataset(period=p)
    client = _get_metar_client()
    try:
        report = analyze_delayed_flight_weather(ds, client, ectrl_id)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Weather lookup failed for flight {ectrl_id}: {exc}") from exc

    if "error" in report:
        raise HTTPException(status_code=404, detail=report["error"])

    flight_row = ds.get_flight(ectrl_id) or {}
    off_block = flight_row.get("actual_off_block_time") or flight_row.get("filed_off_block_time")
    arrival = flight_row.get("actual_arrival_time") or flight_row.get("filed_arrival_time")

    dep_hist, dep_reasons = _fetch_6h_history(client, report.get("adep", ""), off_block)
    arr_hist, arr_reasons = _fetch_6h_history(client, report.get("ades", ""), arrival)

    if report.get("dep_metar") is None:
        report["dep_metar"] = _fallback_same_day_metar(client, report.get("adep", ""), off_block, dep_hist)
    if report.get("arr_metar") is None:
        report["arr_metar"] = _fallback_same_day_metar(client, report.get("ades", ""), arrival, arr_hist)

    report["dep_history_6h"] = dep_hist
    report["arr_history_6h"] = arr_hist
    report["knock_on_reasons"] = dep_reasons + arr_reasons
    report["knock_on_weather_detected"] = len(report["knock_on_reasons"]) > 0
    report["period"] = p
    return _to_native(report)


_METAR_CLIENT_CACHE: MetarClient | None = None


def _get_metar_client() -> MetarClient:
    global _METAR_CLIENT_CACHE
    if _METAR_CLIENT_CACHE is None:
        _METAR_CLIENT_CACHE = MetarClient()
    return _METAR_CLIENT_CACHE


def _to_native(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays into native Python types for FastAPI JSON serialization."""
    if isinstance(obj, dict):
        return {k: _to_native(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_native(v) for v in obj]
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(obj) else float(obj)
    return obj


@router.get("/flights/{ectrl_id}/weather")
def get_flight_weather_attribution(
    ectrl_id: int,
    period: str | None = Query(default=None),
) -> dict[str, Any]:
    """Fetch historical ASOS/METAR weather (including 6h lookback for knock-on impacts) at ADEP and ADES."""
    p = period or _default_period()
    ds = FlightDataset(period=p)
    client = _get_metar_client()
    try:
        report = analyze_delayed_flight_weather(ds, client, ectrl_id)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Weather lookup failed for flight {ectrl_id}: {exc}") from exc

    if "error" in report:
        raise HTTPException(status_code=404, detail=report["error"])

    flight_row = ds.get_flight(ectrl_id) or {}
    off_block = flight_row.get("actual_off_block_time") or flight_row.get("filed_off_block_time")
    arrival = flight_row.get("actual_arrival_time") or flight_row.get("filed_arrival_time")

    dep_hist, dep_reasons = _fetch_6h_history(client, report.get("adep", ""), off_block)
    arr_hist, arr_reasons = _fetch_6h_history(client, report.get("ades", ""), arrival)

    if report.get("dep_metar") is None:
        report["dep_metar"] = _fallback_same_day_metar(client, report.get("adep", ""), off_block, dep_hist)
    if report.get("arr_metar") is None:
        report["arr_metar"] = _fallback_same_day_metar(client, report.get("ades", ""), arrival, arr_hist)

    report["dep_history_6h"] = dep_hist
    report["arr_history_6h"] = arr_hist
    report["knock_on_reasons"] = dep_reasons + arr_reasons
    report["knock_on_weather_detected"] = len(report["knock_on_reasons"]) > 0
    report["period"] = p
    return _to_native(report)
