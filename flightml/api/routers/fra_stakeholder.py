"""
Isolated FastAPI router for the FRA Stakeholder Value-Add Dashboard.

Provides pre-aggregated 12-month empirical FIR boundary performance (202411-202510),
Pure FRA (R=1.0) vs Operational FRA (R=0.85) counterfactuals, aircraft block-time
savings, 12-month seasonality series, multi-horizon (1/5/20-year) ReFuelEU SAF
forecasts, and simplified FIR GeoJSON geometry for Leaflet rendering.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from shapely.geometry import LineString, MultiLineString, mapping
from shapely.ops import linemerge, unary_union

from flightml.config import CACHE_DIR
from flightml.data.dataset import FlightDataset
from flightml.geo.fir_engine import FIREngine
from flightml.geo.geodesy import haversine_nm
from flightml.geo.fra_boundary_engine import (
    ARCHIVE_TOTAL_FLIGHTS,
    CO2_PER_KG_FUEL,
    CONTIGUOUS_12M_PERIODS,
    EUROCONTROL_OFFICIAL_MONTHLY_FLIGHTS_2024,
    EUROCONTROL_OFFICIAL_MONTHLY_FLIGHTS_2025,
    JET_A_PRICE_EUR_PER_KG,
    KG_FUEL_PER_NM_CRUISE,
    analyze_fir_boundary_inefficiencies,
    get_saf_mandate_share,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/v1/fra-dashboard",
    tags=["FRA Stakeholder Dashboard"],
)

DEFAULT_CRUISE_TAS_KTS = 450.0
DEFAULT_CACHE_PATH = CACHE_DIR / "analysis" / "fra_dashboard_202411_202510.parquet"

MONTH_LABELS: dict[str, str] = {
    "202411": "Nov 2024",
    "202412": "Dec 2024",
    "202501": "Jan 2025",
    "202502": "Feb 2025",
    "202503": "Mar 2025",
    "202504": "Apr 2025",
    "202505": "May 2025",
    "202506": "Jun 2025",
    "202507": "Jul 2025",
    "202508": "Aug 2025",
    "202509": "Sep 2025",
    "202510": "Oct 2025",
}

FUEL_REGIME_GROWTH: dict[str, float] = {
    "constant": 0.0,
    "optimistic": 0.015,
    "median": 0.035,
    "shock": 0.065,
}

# Maastricht UAC (MUAC) spans upper airspace over Belgium, Luxembourg, Netherlands, and NW Germany
MUAC_LABEL = "Maastricht UAC (MUAC)"
MUAC_FIRS: set[str] = {"EBURUIR", "EHAAFIR", "EDVVUIR"}


def _clean_country_name(name: str) -> str:
    """Normalize country strings from CRCO/Eurocontrol tables."""
    s = str(name).strip()
    if "rkiye" in s:
        return "Türkiye"
    return s


def _get_country_fir_sets(df: pd.DataFrame) -> dict[str, set[str]]:
    """Map each Country (plus multi-state Maastricht UAC) to all FIRs/UIRs in its scope."""
    mapping_dict: dict[str, set[str]] = {}
    if df.empty:
        return mapping_dict

    for fir_col, country_col in [("fir_a", "country_a"), ("fir_b", "country_b")]:
        for fir_id, country in zip(df[fir_col], df[country_col]):
            c_name = _clean_country_name(country)
            mapping_dict.setdefault(c_name, set()).add(str(fir_id))

    # Ensure Maastricht UAC covers its multi-state upper airspace FIRs
    present_muac = {f for f in MUAC_FIRS if any(f in fset for fset in mapping_dict.values())}
    if present_muac:
        mapping_dict[MUAC_LABEL] = present_muac
        # Also ensure Netherlands & Belg.-Luxembourg include their MUAC upper-airspace links
        if "Netherlands" in mapping_dict:
            mapping_dict["Netherlands"].update({"EHAAFIR"})
        if "Belg.-Luxembourg" in mapping_dict:
            mapping_dict["Belg.-Luxembourg"].update({"EBURUIR", "EBBUFIR"})

    return mapping_dict

# In-memory singletons for sub-50ms responses
_MONTHLY_DF_CACHE: pd.DataFrame | None = None
_FIR_ENGINE_CACHE: FIREngine | None = None
_FIR_CENTROIDS_CACHE: dict[str, tuple[float, float]] | None = None
_FIR_GEOMETRY_CACHE: dict[str, Any] | None = None
_FIR_RAW_GEOMETRY_CACHE: dict[str, Any] | None = None
_BOUNDARY_LINE_CACHE: dict[str, dict[str, Any] | None] = {}


def _get_fir_engine() -> FIREngine:
    global _FIR_ENGINE_CACHE
    if _FIR_ENGINE_CACHE is None:
        _FIR_ENGINE_CACHE = FIREngine()
    return _FIR_ENGINE_CACHE


def _normalize_fir_code(fir_id: str) -> str:
    """Strip trailing FIR/UIR suffix to obtain the 4-letter ICAO FIR prefix."""
    clean = fir_id.strip().upper()
    if clean.endswith("FIR") or clean.endswith("UIR"):
        return clean[:-3]
    return clean


def _pair_to_id(boundary_pair: str) -> str:
    """Convert 'EGTTFIR <-> LFFFUIR' to URL-safe 'EGTTFIR__LFFFUIR'."""
    parts = [p.strip() for p in boundary_pair.split("<->")]
    if len(parts) == 2:
        return f"{parts[0]}__{parts[1]}"
    return re.sub(r"[^A-Za-z0-9_]+", "_", boundary_pair.strip())


def _compute_time_saved(
    detour_nm: float,
    crossings: int | float,
    realization_rate: float,
    cruise_tas_kts: float = DEFAULT_CRUISE_TAS_KTS,
) -> tuple[float, float]:
    """
    Compute per-crossing minutes saved and total annual aircraft-hours saved.

    Returns:
        (time_saved_min_per_flight, time_saved_hours_total)
    """
    tas = max(200.0, float(cruise_tas_kts))
    realized_detour_nm = max(0.0, float(detour_nm)) * float(realization_rate)
    min_per_flight = (realized_detour_nm / tas) * 60.0
    hours_total = (float(crossings) * min_per_flight) / 60.0
    return round(min_per_flight, 2), round(hours_total, 1)


def _get_fir_centroids_and_geoms() -> tuple[dict[str, tuple[float, float]], dict[str, Any]]:
    """Build simplified GeoJSON-ready geometries and centroids per FIR airspace_id."""
    global _FIR_CENTROIDS_CACHE, _FIR_GEOMETRY_CACHE, _FIR_RAW_GEOMETRY_CACHE
    if _FIR_CENTROIDS_CACHE is not None and _FIR_GEOMETRY_CACHE is not None and _FIR_RAW_GEOMETRY_CACHE is not None:
        return _FIR_CENTROIDS_CACHE, _FIR_GEOMETRY_CACHE

    fe = _get_fir_engine()
    grouped: dict[str, list[Any]] = {}
    for sector in fe.sectors:
        grouped.setdefault(sector.airspace_id, []).append(sector.polygon)

    centroids: dict[str, tuple[float, float]] = {}
    geoms: dict[str, Any] = {}
    raw_geoms: dict[str, Any] = {}
    for airspace_id, polys in grouped.items():
        merged = unary_union(polys) if len(polys) > 1 else polys[0]
        raw_geoms[airspace_id] = merged
        simplified = merged.simplify(0.015, preserve_topology=True)
        pt = simplified.representative_point()
        centroids[airspace_id] = (round(float(pt.y), 4), round(float(pt.x), 4))
        geoms[airspace_id] = simplified

    _FIR_CENTROIDS_CACHE = centroids
    _FIR_GEOMETRY_CACHE = geoms
    _FIR_RAW_GEOMETRY_CACHE = raw_geoms
    return centroids, geoms


def _resolve_raw_fir_geom(fir_id: str) -> Any | None:
    """Resolve raw unsimplified FIR polygon with 4-letter ICAO prefix fallback (e.g. BIRDFIR -> BIRD)."""
    _get_fir_centroids_and_geoms()
    if _FIR_RAW_GEOMETRY_CACHE is None:
        return None
    if fir_id in _FIR_RAW_GEOMETRY_CACHE:
        return _FIR_RAW_GEOMETRY_CACHE[fir_id]
    prefix = fir_id[:4].upper()
    for k, geom in _FIR_RAW_GEOMETRY_CACHE.items():
        if k.upper().startswith(prefix):
            return geom
    return None


def _extract_shared_boundary_geojson(fir_a: str, fir_b: str) -> dict[str, Any] | None:
    """
    Extract the continuous shared border LineString/MultiLineString between two FIR/UIR polygons
    using unsimplified geometry + small topological buffer to avoid simplification gaps.
    """
    cache_key = f"{fir_a}__{fir_b}"
    if cache_key in _BOUNDARY_LINE_CACHE:
        return _BOUNDARY_LINE_CACHE[cache_key]

    ga = _resolve_raw_fir_geom(fir_a)
    gb = _resolve_raw_fir_geom(fir_b)
    if ga is None or gb is None:
        _BOUNDARY_LINE_CACHE[cache_key] = None
        return None

    def _only_lines(geom: Any) -> list[LineString]:
        if geom.is_empty:
            return []
        if isinstance(geom, LineString):
            return [geom] if geom.length > 0.01 else []
        if isinstance(geom, MultiLineString):
            return [g for g in geom.geoms if g.length > 0.01]
        if hasattr(geom, "geoms"):
            out: list[LineString] = []
            for sub in geom.geoms:
                out.extend(_only_lines(sub))
            return out
        return []

    lines = _only_lines(ga.boundary.intersection(gb.buffer(0.08)))
    if not lines:
        lines = _only_lines(gb.boundary.intersection(ga.buffer(0.08)))

    if not lines:
        _BOUNDARY_LINE_CACHE[cache_key] = None
        return None

    merged = linemerge(lines) if len(lines) > 1 else lines[0]
    merged_simplified = merged.simplify(0.008, preserve_topology=True)
    gj = mapping(merged_simplified)
    _BOUNDARY_LINE_CACHE[cache_key] = gj
    return gj


def build_or_load_boundary_cache(
    cache_path: Path = DEFAULT_CACHE_PATH,
    force_rebuild: bool = False,
) -> pd.DataFrame:
    """
    Load the pre-aggregated 12-month (202411-202510) FRA boundary cache, or build it
    once from FlightML's empirical `analyze_fir_boundary_inefficiencies` engine.
    """
    global _MONTHLY_DF_CACHE
    if _MONTHLY_DF_CACHE is not None and not force_rebuild:
        return _MONTHLY_DF_CACHE

    if cache_path.exists() and not force_rebuild:
        df = pd.read_parquet(cache_path)
        if "country_a" in df.columns:
            df["country_a"] = df["country_a"].map(_clean_country_name)
        if "country_b" in df.columns:
            df["country_b"] = df["country_b"].map(_clean_country_name)
        _MONTHLY_DF_CACHE = df
        return df

    rows: list[dict[str, Any]] = []
    for period in CONTIGUOUS_12M_PERIODS:
        try:
            ds = FlightDataset(period=period)
            rep = analyze_fir_boundary_inefficiencies(
                dataset=ds,
                min_flights=500,
                limit=250,
                cross_border_only=False,
            )
        except Exception as exc:
            logger.warning("Skipping period %s during FRA dashboard cache build: %s", period, exc)
            continue

        m_str = period[4:]
        if period.startswith("2024"):
            off_fl = EUROCONTROL_OFFICIAL_MONTHLY_FLIGHTS_2024.get(m_str, 780000)
        else:
            off_fl = EUROCONTROL_OFFICIAL_MONTHLY_FLIGHTS_2025.get(m_str, 927020)
        arch_fl = ARCHIVE_TOTAL_FLIGHTS.get(period, 850000)
        scale_factor = off_fl / max(1, arch_fl)

        for b in rep.boundaries:
            rows.append(
                {
                    "period": period,
                    "month_label": MONTH_LABELS.get(period, period),
                    "pair_id": _pair_to_id(b.boundary_pair),
                    "boundary_pair": b.boundary_pair,
                    "fir_a": b.fir_a,
                    "fir_b": b.fir_b,
                    "fir_a_code": _normalize_fir_code(b.fir_a),
                    "fir_b_code": _normalize_fir_code(b.fir_b),
                    "country_a": _clean_country_name(b.country_a),
                    "country_b": _clean_country_name(b.country_b),
                    "is_cross_border": bool(b.is_cross_border),
                    "total_crossings_raw": int(b.total_crossings),
                    "total_crossings_scaled": int(round(b.total_crossings * scale_factor)),
                    "flow_a_to_b": int(b.flow_a_to_b),
                    "flow_b_to_a": int(b.flow_b_to_a),
                    "scale_factor": round(scale_factor, 5),
                    "flights_eurocontrol": int(off_fl),
                    "flights_archive": int(arch_fl),
                    "avg_dwell_prior_min": float(b.avg_dwell_prior_min),
                    "avg_dwell_next_min": float(b.avg_dwell_next_min),
                    "avg_dwell_excess_min": float(b.avg_dwell_excess_min),
                    "directness_index_pct": float(b.directness_index_pct),
                    "mean_detour_nm": float(b.mean_detour_nm),
                    "deflection_angle_deg": float(b.deflection_angle_deg),
                    "waypoint_funneling_score": float(b.waypoint_funneling_score),
                    "fra_classification": str(b.fra_classification),
                    "fra_priority_score": float(b.fra_priority_score),
                    "detour_deviation_pct": float(b.detour_deviation_pct),
                    "co2_deviation_pct": float(b.co2_deviation_pct),
                }
            )

    df = pd.DataFrame(rows)
    if not df.empty:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
    _MONTHLY_DF_CACHE = df
    return df


def _filter_period_range(df: pd.DataFrame, period_range: str) -> pd.DataFrame:
    if df.empty or not period_range or period_range == "202411-202510":
        return df
    if "-" in period_range:
        start_p, end_p = [x.strip() for x in period_range.split("-", 1)]
        return df[(df["period"] >= start_p) & (df["period"] <= end_p)]
    periods = {x.strip() for x in period_range.split(",") if x.strip()}
    return df[df["period"].isin(periods)]


def _compute_counterfactual_metrics(
    crossings: int,
    mean_detour_nm: float,
    realization_rate: float,
    cruise_tas_kts: float,
    jet_a_eur_per_kg: float = JET_A_PRICE_EUR_PER_KG,
    kg_fuel_per_nm: float = KG_FUEL_PER_NM_CRUISE,
    co2_per_kg_fuel: float = CO2_PER_KG_FUEL,
) -> dict[str, float]:
    detour_nm_saved = crossings * mean_detour_nm * realization_rate
    fuel_saved_tonnes = (detour_nm_saved * kg_fuel_per_nm) / 1000.0
    co2_mitigated_tonnes = fuel_saved_tonnes * co2_per_kg_fuel
    cost_saved_eur = fuel_saved_tonnes * 1000.0 * jet_a_eur_per_kg
    time_min, time_hours = _compute_time_saved(mean_detour_nm, crossings, realization_rate, cruise_tas_kts)
    return {
        "realization_rate": round(realization_rate, 3),
        "detour_nm_saved": round(detour_nm_saved, 1),
        "fuel_saved_tonnes": round(fuel_saved_tonnes, 1),
        "co2_mitigated_tonnes": round(co2_mitigated_tonnes, 1),
        "cost_saved_eur": round(cost_saved_eur, 2),
        "time_saved_min_per_flight": time_min,
        "time_saved_hours_total": time_hours,
    }


def _aggregate_boundaries(
    df: pd.DataFrame,
    fir: str | None = None,
    country: str | None = None,
    cross_border_only: bool = True,
    min_crossings: int = 1000,
    realization_rate: float = 0.85,
    cruise_tas_kts: float = DEFAULT_CRUISE_TAS_KTS,
    jet_a_eur_per_kg: float = JET_A_PRICE_EUR_PER_KG,
    kg_fuel_per_nm: float = KG_FUEL_PER_NM_CRUISE,
    co2_per_kg_fuel: float = CO2_PER_KG_FUEL,
) -> list[dict[str, Any]]:
    if df.empty:
        return []

    sub = df.copy()
    if cross_border_only:
        sub = sub[sub["is_cross_border"]]

    if country and country.strip().upper() != "ALL":
        country_map = _get_country_fir_sets(df)
        target_firs = country_map.get(country.strip(), set())
        if not target_firs:
            # Case-insensitive fallback
            c_lower = country.strip().lower()
            for k, v in country_map.items():
                if k.lower() == c_lower:
                    target_firs = v
                    break
        if not target_firs:
            return []
        sub = sub[(sub["fir_a"].isin(target_firs)) | (sub["fir_b"].isin(target_firs))]

    if fir and fir.strip().upper() != "ALL":
        fir_clean = fir.strip().upper()
        fir_code = _normalize_fir_code(fir_clean)
        sub = sub[
            (sub["fir_a"] == fir_clean)
            | (sub["fir_b"] == fir_clean)
            | (sub["fir_a_code"] == fir_code)
            | (sub["fir_b_code"] == fir_code)
        ]

    if sub.empty:
        return []

    centroids, _ = _get_fir_centroids_and_geoms()

    grouped_rows: list[dict[str, Any]] = []
    for pair_id, grp in sub.groupby("pair_id", sort=False):
        crossings = int(grp["total_crossings_scaled"].sum())
        if crossings < min_crossings:
            continue

        weights = grp["total_crossings_scaled"].clip(lower=1)
        mean_detour_nm = float((grp["mean_detour_nm"] * weights).sum() / weights.sum())
        directness_pct = float((grp["directness_index_pct"] * weights).sum() / weights.sum())
        detour_dev_pct = float((grp["detour_deviation_pct"] * weights).sum() / weights.sum())
        fra_bpi = float((grp["fra_priority_score"] * weights).sum() / weights.sum())
        dwell_excess = float((grp["avg_dwell_excess_min"] * weights).sum() / weights.sum())
        deflection_deg = float((grp["deflection_angle_deg"] * weights).sum() / weights.sum())

        first = grp.iloc[0]
        fir_a = str(first["fir_a"])
        fir_b = str(first["fir_b"])
        c_a = centroids.get(fir_a)
        c_b = centroids.get(fir_b)

        # Pick most frequent classification across the 12 months
        classification = str(grp["fra_classification"].mode().iloc[0])

        selected_cf = _compute_counterfactual_metrics(
            crossings=crossings,
            mean_detour_nm=mean_detour_nm,
            realization_rate=realization_rate,
            cruise_tas_kts=cruise_tas_kts,
            jet_a_eur_per_kg=jet_a_eur_per_kg,
            kg_fuel_per_nm=kg_fuel_per_nm,
            co2_per_kg_fuel=co2_per_kg_fuel,
        )
        pure_cf = _compute_counterfactual_metrics(
            crossings=crossings,
            mean_detour_nm=mean_detour_nm,
            realization_rate=1.0,
            cruise_tas_kts=cruise_tas_kts,
            jet_a_eur_per_kg=jet_a_eur_per_kg,
            kg_fuel_per_nm=kg_fuel_per_nm,
            co2_per_kg_fuel=co2_per_kg_fuel,
        )
        operational_cf = _compute_counterfactual_metrics(
            crossings=crossings,
            mean_detour_nm=mean_detour_nm,
            realization_rate=0.85,
            cruise_tas_kts=cruise_tas_kts,
            jet_a_eur_per_kg=jet_a_eur_per_kg,
            kg_fuel_per_nm=kg_fuel_per_nm,
            co2_per_kg_fuel=co2_per_kg_fuel,
        )

        grouped_rows.append(
            {
                "pair_id": str(pair_id),
                "boundary_pair": str(first["boundary_pair"]),
                "fir_a": fir_a,
                "fir_b": fir_b,
                "fir_a_code": str(first["fir_a_code"]),
                "fir_b_code": str(first["fir_b_code"]),
                "country_a": str(first["country_a"]),
                "country_b": str(first["country_b"]),
                "is_cross_border": bool(first["is_cross_border"]),
                "months_observed": int(grp["period"].nunique()),
                "total_crossings": crossings,
                "raw_crossings": int(grp["total_crossings_raw"].sum()),
                "mean_detour_nm": round(mean_detour_nm, 2),
                "directness_index_pct": round(directness_pct, 2),
                "detour_deviation_pct": round(detour_dev_pct, 2),
                "avg_dwell_excess_min": round(dwell_excess, 2),
                "deflection_angle_deg": round(deflection_deg, 1),
                "fra_classification": classification,
                "fra_priority_score": round(fra_bpi, 1),
                "lat_a": c_a[0] if c_a else None,
                "lon_a": c_a[1] if c_a else None,
                "lat_b": c_b[0] if c_b else None,
                "lon_b": c_b[1] if c_b else None,
                # Selected realization_rate metrics
                **selected_cf,
                # Side-by-side counterfactuals
                "pure_fra": pure_cf,
                "operational_fra": operational_cf,
                "operational_gap_hours": round(pure_cf["time_saved_hours_total"] - operational_cf["time_saved_hours_total"], 1),
                "operational_gap_eur": round(pure_cf["cost_saved_eur"] - operational_cf["cost_saved_eur"], 2),
            }
        )

    grouped_rows.sort(key=lambda r: (r["fra_priority_score"], r["cost_saved_eur"]), reverse=True)
    for idx, row in enumerate(grouped_rows, start=1):
        row["priority_rank"] = idx
    return grouped_rows


@router.get("/overview")
def get_fra_dashboard_overview(
    period_range: str = Query(default="202411-202510", description="Period range e.g. 202411-202510"),
    realization_rate: float = Query(default=0.85, ge=0.1, le=1.0),
    cruise_tas_kts: float = Query(default=DEFAULT_CRUISE_TAS_KTS, ge=250.0, le=550.0),
    cross_border_only: bool = Query(default=True),
    kg_fuel_per_nm: float = Query(default=KG_FUEL_PER_NM_CRUISE, ge=0.5, le=15.0),
    co2_per_kg_fuel: float = Query(default=CO2_PER_KG_FUEL, ge=1.0, le=5.0),
    jet_a_eur_per_kg: float = Query(default=JET_A_PRICE_EUR_PER_KG, ge=0.1, le=5.0),
) -> dict[str, Any]:
    """Pan-European 12-month FRA Stakeholder Executive Summary."""
    df = _filter_period_range(build_or_load_boundary_cache(), period_range)
    boundaries = _aggregate_boundaries(
        df,
        cross_border_only=cross_border_only,
        min_crossings=1000,
        realization_rate=realization_rate,
        cruise_tas_kts=cruise_tas_kts,
        jet_a_eur_per_kg=jet_a_eur_per_kg,
        kg_fuel_per_nm=kg_fuel_per_nm,
        co2_per_kg_fuel=co2_per_kg_fuel,
    )
    prime = [b for b in boundaries if "PRIME" in b["fra_classification"]]
    likely_fra = [b for b in boundaries if "LIKELY_CROSS_BORDER_FRA" in b["fra_classification"]]

    total_crossings = sum(b["total_crossings"] for b in boundaries)
    total_time_hours = round(sum(b["time_saved_hours_total"] for b in boundaries), 1)
    total_detour_nm = round(sum(b["detour_nm_saved"] for b in boundaries), 1)
    total_fuel_t = round(sum(b["fuel_saved_tonnes"] for b in boundaries), 1)
    total_co2_t = round(sum(b["co2_mitigated_tonnes"] for b in boundaries), 1)
    total_cost_eur = round(sum(b["cost_saved_eur"] for b in boundaries), 2)

    pure_cost_eur = round(sum(b["pure_fra"]["cost_saved_eur"] for b in boundaries), 2)
    pure_hours = round(sum(b["pure_fra"]["time_saved_hours_total"] for b in boundaries), 1)

    return {
        "period_range": period_range,
        "months_count": int(df["period"].nunique()) if not df.empty else 0,
        "realization_rate": realization_rate,
        "cruise_tas_kts": cruise_tas_kts,
        "total_boundaries": len(boundaries),
        "prime_bottleneck_count": len(prime),
        "likely_fra_count": len(likely_fra),
        "total_crossings": total_crossings,
        "total_time_saved_hours": total_time_hours,
        "total_detour_nm_saved": total_detour_nm,
        "total_fuel_saved_tonnes": total_fuel_t,
        "total_co2_mitigated_tonnes": total_co2_t,
        "total_cost_saved_eur": total_cost_eur,
        "pure_fra_total_cost_eur": pure_cost_eur,
        "pure_fra_total_hours": pure_hours,
        "top_prime_boundaries": boundaries[:7],
    }


@router.get("/firs")
def list_fra_dashboard_firs(
    period_range: str = Query(default="202411-202510"),
    realization_rate: float = Query(default=0.85, ge=0.1, le=1.0),
    cruise_tas_kts: float = Query(default=DEFAULT_CRUISE_TAS_KTS, ge=250.0, le=550.0),
    cross_border_only: bool = Query(default=True),
    kg_fuel_per_nm: float = Query(default=KG_FUEL_PER_NM_CRUISE, ge=0.5, le=15.0),
    co2_per_kg_fuel: float = Query(default=CO2_PER_KG_FUEL, ge=1.0, le=5.0),
    jet_a_eur_per_kg: float = Query(default=JET_A_PRICE_EUR_PER_KG, ge=0.1, le=5.0),
) -> dict[str, Any]:
    """List all European FIRs with aggregated perimeter FRA-BPI, crossings, and time/fuel/CO2 totals."""
    df = _filter_period_range(build_or_load_boundary_cache(), period_range)
    boundaries = _aggregate_boundaries(
        df,
        cross_border_only=cross_border_only,
        min_crossings=1000,
        realization_rate=realization_rate,
        cruise_tas_kts=cruise_tas_kts,
        jet_a_eur_per_kg=jet_a_eur_per_kg,
        kg_fuel_per_nm=kg_fuel_per_nm,
        co2_per_kg_fuel=co2_per_kg_fuel,
    )
    centroids, _ = _get_fir_centroids_and_geoms()

    fir_acc: dict[str, dict[str, Any]] = {}
    for b in boundaries:
        for side_fir, side_code, side_country in [
            (b["fir_a"], b["fir_a_code"], b["country_a"]),
            (b["fir_b"], b["fir_b_code"], b["country_b"]),
        ]:
            if side_fir not in fir_acc:
                pt = centroids.get(side_fir)
                fir_acc[side_fir] = {
                    "fir_id": side_fir,
                    "fir_code": side_code,
                    "country": side_country,
                    "centroid_lat": pt[0] if pt else None,
                    "centroid_lon": pt[1] if pt else None,
                    "interface_count": 0,
                    "prime_interface_count": 0,
                    "total_crossings": 0,
                    "weighted_detour_sum": 0.0,
                    "weighted_bpi_sum": 0.0,
                    "max_fra_bpi": 0.0,
                    "time_saved_hours_total": 0.0,
                    "detour_nm_saved": 0.0,
                    "fuel_saved_tonnes": 0.0,
                    "co2_mitigated_tonnes": 0.0,
                    "cost_saved_eur": 0.0,
                }
            acc = fir_acc[side_fir]
            acc["interface_count"] += 1
            if "PRIME" in b["fra_classification"]:
                acc["prime_interface_count"] += 1
            acc["total_crossings"] += b["total_crossings"]
            acc["weighted_detour_sum"] += b["mean_detour_nm"] * b["total_crossings"]
            acc["weighted_bpi_sum"] += b["fra_priority_score"] * b["total_crossings"]
            acc["max_fra_bpi"] = max(acc["max_fra_bpi"], b["fra_priority_score"])
            acc["time_saved_hours_total"] += b["time_saved_hours_total"]
            acc["detour_nm_saved"] += b["detour_nm_saved"]
            acc["fuel_saved_tonnes"] += b["fuel_saved_tonnes"]
            acc["co2_mitigated_tonnes"] += b["co2_mitigated_tonnes"]
            acc["cost_saved_eur"] += b["cost_saved_eur"]

    firs_out: list[dict[str, Any]] = []
    for acc in fir_acc.values():
        c = max(1, acc["total_crossings"])
        mean_detour = acc["weighted_detour_sum"] / c
        avg_bpi = acc["weighted_bpi_sum"] / c
        firs_out.append(
            {
                "fir_id": acc["fir_id"],
                "fir_code": acc["fir_code"],
                "country": acc["country"],
                "centroid_lat": acc["centroid_lat"],
                "centroid_lon": acc["centroid_lon"],
                "interface_count": acc["interface_count"],
                "prime_interface_count": acc["prime_interface_count"],
                "total_crossings": acc["total_crossings"],
                "mean_detour_nm": round(mean_detour, 2),
                "avg_fra_bpi": round(avg_bpi, 1),
                "max_fra_bpi": round(acc["max_fra_bpi"], 1),
                "time_saved_hours_total": round(acc["time_saved_hours_total"], 1),
                "detour_nm_saved": round(acc["detour_nm_saved"], 1),
                "fuel_saved_tonnes": round(acc["fuel_saved_tonnes"], 1),
                "co2_mitigated_tonnes": round(acc["co2_mitigated_tonnes"], 1),
                "cost_saved_eur": round(acc["cost_saved_eur"], 2),
            }
        )

    firs_out.sort(key=lambda x: x["cost_saved_eur"], reverse=True)
    return {"period_range": period_range, "realization_rate": realization_rate, "count": len(firs_out), "firs": firs_out}


@router.get("/countries")
def list_fra_dashboard_countries(
    period_range: str = Query(default="202411-202510"),
    realization_rate: float = Query(default=0.85, ge=0.1, le=1.0),
    cruise_tas_kts: float = Query(default=DEFAULT_CRUISE_TAS_KTS, ge=250.0, le=550.0),
    cross_border_only: bool = Query(default=True),
    kg_fuel_per_nm: float = Query(default=KG_FUEL_PER_NM_CRUISE, ge=0.5, le=15.0),
    co2_per_kg_fuel: float = Query(default=CO2_PER_KG_FUEL, ge=1.0, le=5.0),
    jet_a_eur_per_kg: float = Query(default=JET_A_PRICE_EUR_PER_KG, ge=0.1, le=5.0),
) -> dict[str, Any]:
    """List all European countries (and multi-state Maastricht UAC) with unified totals and per-FIR breakdown."""
    df = _filter_period_range(build_or_load_boundary_cache(), period_range)
    country_map = _get_country_fir_sets(df)
    all_boundaries = _aggregate_boundaries(
        df,
        cross_border_only=cross_border_only,
        min_crossings=1000,
        realization_rate=realization_rate,
        cruise_tas_kts=cruise_tas_kts,
        jet_a_eur_per_kg=jet_a_eur_per_kg,
        kg_fuel_per_nm=kg_fuel_per_nm,
        co2_per_kg_fuel=co2_per_kg_fuel,
    )
    firs_resp = list_fra_dashboard_firs(
        period_range=period_range,
        realization_rate=realization_rate,
        cruise_tas_kts=cruise_tas_kts,
        cross_border_only=cross_border_only,
        kg_fuel_per_nm=kg_fuel_per_nm,
        co2_per_kg_fuel=co2_per_kg_fuel,
        jet_a_eur_per_kg=jet_a_eur_per_kg,
    )
    fir_lookup = {f["fir_id"]: f for f in firs_resp["firs"]}

    countries_out: list[dict[str, Any]] = []
    for c_name, fir_set in country_map.items():
        # Unified country calculation: every boundary touching any FIR in this country (counted once)
        c_boundaries = [
            b for b in all_boundaries if b["fir_a"] in fir_set or b["fir_b"] in fir_set
        ]
        if not c_boundaries:
            continue

        total_crossings = sum(b["total_crossings"] for b in c_boundaries)
        weighted_detour = sum(b["mean_detour_nm"] * b["total_crossings"] for b in c_boundaries) / max(1, total_crossings)
        weighted_bpi = sum(b["fra_priority_score"] * b["total_crossings"] for b in c_boundaries) / max(1, total_crossings)

        per_fir = [fir_lookup[fid] for fid in sorted(fir_set) if fid in fir_lookup]
        per_fir.sort(key=lambda x: x["cost_saved_eur"], reverse=True)

        countries_out.append(
            {
                "country": c_name,
                "is_multinational": c_name == MUAC_LABEL,
                "firs": sorted(fir_set),
                "fir_count": len(per_fir),
                "interface_count": len(c_boundaries),
                "prime_interface_count": sum(1 for b in c_boundaries if "PRIME" in b["fra_classification"]),
                "total_crossings": total_crossings,
                "mean_detour_nm": round(weighted_detour, 2),
                "avg_fra_bpi": round(weighted_bpi, 1),
                "time_saved_hours_total": round(sum(b["time_saved_hours_total"] for b in c_boundaries), 1),
                "detour_nm_saved": round(sum(b["detour_nm_saved"] for b in c_boundaries), 1),
                "fuel_saved_tonnes": round(sum(b["fuel_saved_tonnes"] for b in c_boundaries), 1),
                "co2_mitigated_tonnes": round(sum(b["co2_mitigated_tonnes"] for b in c_boundaries), 1),
                "cost_saved_eur": round(sum(b["cost_saved_eur"] for b in c_boundaries), 2),
                "pure_fra_cost_saved_eur": round(sum(b["pure_fra"]["cost_saved_eur"] for b in c_boundaries), 2),
                "per_fir_breakdown": per_fir,
            }
        )

    countries_out.sort(key=lambda x: x["cost_saved_eur"], reverse=True)
    return {
        "period_range": period_range,
        "realization_rate": realization_rate,
        "count": len(countries_out),
        "countries": countries_out,
    }


@router.get("/boundaries")
def get_fra_dashboard_boundaries(
    fir: str | None = Query(default=None, description="Filter to interfaces touching this FIR (e.g. LFFF or LFFFUIR)"),
    country: str | None = Query(default=None, description="Filter to all FIRs in this country (or Maastricht UAC (MUAC))"),
    period_range: str = Query(default="202411-202510"),
    min_crossings: int = Query(default=1000, ge=0),
    cross_border_only: bool = Query(default=True),
    realization_rate: float = Query(default=0.85, ge=0.1, le=1.0),
    cruise_tas_kts: float = Query(default=DEFAULT_CRUISE_TAS_KTS, ge=250.0, le=550.0),
    kg_fuel_per_nm: float = Query(default=KG_FUEL_PER_NM_CRUISE, ge=0.5, le=15.0),
    co2_per_kg_fuel: float = Query(default=CO2_PER_KG_FUEL, ge=1.0, le=5.0),
    jet_a_eur_per_kg: float = Query(default=JET_A_PRICE_EUR_PER_KG, ge=0.1, le=5.0),
    limit: int = Query(default=150, ge=1, le=500),
) -> dict[str, Any]:
    """Filterable table of boundary pairs with Empirical vs Pure/Operational FRA deltas."""
    df = _filter_period_range(build_or_load_boundary_cache(), period_range)
    boundaries = _aggregate_boundaries(
        df,
        fir=fir,
        country=country,
        cross_border_only=cross_border_only,
        min_crossings=min_crossings,
        realization_rate=realization_rate,
        cruise_tas_kts=cruise_tas_kts,
        jet_a_eur_per_kg=jet_a_eur_per_kg,
        kg_fuel_per_nm=kg_fuel_per_nm,
        co2_per_kg_fuel=co2_per_kg_fuel,
    )[:limit]
    return {
        "fir": fir,
        "country": country,
        "period_range": period_range,
        "realization_rate": realization_rate,
        "cruise_tas_kts": cruise_tas_kts,
        "count": len(boundaries),
        "boundaries": boundaries,
    }


def _select_pair_or_fir_df(df: pd.DataFrame, pair_id: str, cross_border_only: bool = True) -> pd.DataFrame:
    sub = df[df["is_cross_border"]] if cross_border_only else df
    key = pair_id.strip()
    key_upper = key.upper()
    if key_upper == "ALL":
        return sub
    if key_upper.startswith("COUNTRY:"):
        c_name = key.split(":", 1)[1].strip()
        country_map = _get_country_fir_sets(df)
        target_firs = country_map.get(c_name, set())
        if not target_firs:
            c_lower = c_name.lower()
            for k, v in country_map.items():
                if k.lower() == c_lower:
                    target_firs = v
                    break
        if not target_firs:
            return pd.DataFrame()
        return sub[(sub["fir_a"].isin(target_firs)) | (sub["fir_b"].isin(target_firs))]
    if key_upper.startswith("FIR:"):
        fir_target = key_upper.split(":", 1)[1].strip()
        fir_code = _normalize_fir_code(fir_target)
        return sub[
            (sub["fir_a"] == fir_target)
            | (sub["fir_b"] == fir_target)
            | (sub["fir_a_code"] == fir_code)
            | (sub["fir_b_code"] == fir_code)
        ]

    # Exact pair_id match or shorthand like EGTT_LFFF
    exact = sub[sub["pair_id"].str.upper() == key_upper]
    if not exact.empty:
        return exact
    if "_" in key_upper and "__" not in key_upper:
        a, b = key_upper.split("_", 1)
        code_match = sub[
            ((sub["fir_a_code"] == a) & (sub["fir_b_code"] == b))
            | ((sub["fir_a_code"] == b) & (sub["fir_b_code"] == a))
        ]
        if not code_match.empty:
            return code_match
    return pd.DataFrame()


@router.get("/boundaries/geometry")
def get_boundary_gateway_geometries(
    fir: str | None = Query(default=None),
    country: str | None = Query(default=None),
    period_range: str = Query(default="202411-202510"),
    min_crossings: int = Query(default=1000, ge=0),
    cross_border_only: bool = Query(default=True),
    realization_rate: float = Query(default=0.85, ge=0.1, le=1.0),
    cruise_tas_kts: float = Query(default=DEFAULT_CRUISE_TAS_KTS, ge=250.0, le=550.0),
    kg_fuel_per_nm: float = Query(default=KG_FUEL_PER_NM_CRUISE, ge=0.5, le=15.0),
    co2_per_kg_fuel: float = Query(default=CO2_PER_KG_FUEL, ge=1.0, le=5.0),
    jet_a_eur_per_kg: float = Query(default=JET_A_PRICE_EUR_PER_KG, ge=0.1, le=5.0),
    limit: int = Query(default=150, ge=1, le=500),
) -> dict[str, Any]:
    """Return GeoJSON LineString/MultiLineString features for actual shared FIR boundary gateways."""
    df = _filter_period_range(build_or_load_boundary_cache(), period_range)
    boundaries = _aggregate_boundaries(
        df,
        fir=fir,
        country=country,
        cross_border_only=cross_border_only,
        min_crossings=min_crossings,
        realization_rate=realization_rate,
        cruise_tas_kts=cruise_tas_kts,
        jet_a_eur_per_kg=jet_a_eur_per_kg,
        kg_fuel_per_nm=kg_fuel_per_nm,
        co2_per_kg_fuel=co2_per_kg_fuel,
    )[:limit]

    features: list[dict[str, Any]] = []
    for b in boundaries:
        geom = _extract_shared_boundary_geojson(b["fir_a"], b["fir_b"])
        if geom is None:
            continue
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "pair_id": b["pair_id"],
                    "boundary_pair": b["boundary_pair"],
                    "country_a": b["country_a"],
                    "country_b": b["country_b"],
                    "fra_classification": b["fra_classification"],
                    "fra_priority_score": b["fra_priority_score"],
                    "total_crossings": b["total_crossings"],
                    "mean_detour_nm": b["mean_detour_nm"],
                    "time_saved_min_per_flight": b["time_saved_min_per_flight"],
                    "cost_saved_eur": b["cost_saved_eur"],
                },
                "geometry": geom,
            }
        )

    return {
        "type": "FeatureCollection",
        "count": len(features),
        "features": features,
    }


@router.get("/boundaries/{pair_id}/monthly")
def get_boundary_monthly_series(
    pair_id: str,
    realization_rate: float = Query(default=0.85, ge=0.1, le=1.0),
    cruise_tas_kts: float = Query(default=DEFAULT_CRUISE_TAS_KTS, ge=250.0, le=550.0),
    cross_border_only: bool = Query(default=True),
    kg_fuel_per_nm: float = Query(default=KG_FUEL_PER_NM_CRUISE, ge=0.5, le=15.0),
    co2_per_kg_fuel: float = Query(default=CO2_PER_KG_FUEL, ge=1.0, le=5.0),
    jet_a_eur_per_kg: float = Query(default=JET_A_PRICE_EUR_PER_KG, ge=0.1, le=5.0),
) -> dict[str, Any]:
    """12-month seasonality series (202411 to 202510) for a boundary pair, FIR:<id>, or ALL."""
    df = build_or_load_boundary_cache()
    sub = _select_pair_or_fir_df(df, pair_id, cross_border_only=cross_border_only)
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"No boundary records found for '{pair_id}'")

    monthly: list[dict[str, Any]] = []
    for period in CONTIGUOUS_12M_PERIODS:
        p_df = sub[sub["period"] == period]
        if p_df.empty:
            continue
        crossings = int(p_df["total_crossings_scaled"].sum())
        weights = p_df["total_crossings_scaled"].clip(lower=1)
        mean_detour = float((p_df["mean_detour_nm"] * weights).sum() / weights.sum())
        directness = float((p_df["directness_index_pct"] * weights).sum() / weights.sum())
        cf = _compute_counterfactual_metrics(
            crossings=crossings,
            mean_detour_nm=mean_detour,
            realization_rate=realization_rate,
            cruise_tas_kts=cruise_tas_kts,
            jet_a_eur_per_kg=jet_a_eur_per_kg,
            kg_fuel_per_nm=kg_fuel_per_nm,
            co2_per_kg_fuel=co2_per_kg_fuel,
        )
        m_str = period[4:]
        season = "Winter" if m_str in ("12", "01", "02") else ("Spring" if m_str in ("03", "04", "05") else ("Summer" if m_str in ("06", "07", "08") else "Autumn"))
        monthly.append(
            {
                "period": period,
                "month_label": MONTH_LABELS.get(period, period),
                "season": season,
                "crossings": crossings,
                "mean_detour_nm": round(mean_detour, 2),
                "directness_index_pct": round(directness, 2),
                **cf,
            }
        )

    return {
        "pair_id": pair_id,
        "realization_rate": realization_rate,
        "cruise_tas_kts": cruise_tas_kts,
        "months": monthly,
    }


@router.get("/boundaries/{pair_id}/forecast")
def get_boundary_forecast(
    pair_id: str,
    realization_rate: float = Query(default=0.85, ge=0.1, le=1.0),
    traffic_growth_pct: float = Query(default=2.0, ge=-5.0, le=10.0),
    fuel_regime: str = Query(default="median", description="constant | optimistic | median | shock"),
    cruise_tas_kts: float = Query(default=DEFAULT_CRUISE_TAS_KTS, ge=250.0, le=550.0),
    cross_border_only: bool = Query(default=True),
    kg_fuel_per_nm: float = Query(default=KG_FUEL_PER_NM_CRUISE, ge=0.5, le=15.0),
    co2_per_kg_fuel: float = Query(default=CO2_PER_KG_FUEL, ge=1.0, le=5.0),
    jet_a_eur_per_kg: float = Query(default=JET_A_PRICE_EUR_PER_KG, ge=0.1, le=5.0),
    saf_lifecycle_reduction: float = Query(default=0.80, ge=0.0, le=1.0),
) -> dict[str, Any]:
    """Parameterized 1/5/20-year FRA benefit forecast with ReFuelEU SAF blending schedule."""
    if fuel_regime not in FUEL_REGIME_GROWTH:
        raise HTTPException(status_code=400, detail=f"Invalid fuel_regime '{fuel_regime}'. Choose from {list(FUEL_REGIME_GROWTH)}")

    df = build_or_load_boundary_cache()
    sub = _select_pair_or_fir_df(df, pair_id, cross_border_only=cross_border_only)
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"No boundary records found for '{pair_id}'")

    annual_crossings = int(sub["total_crossings_scaled"].sum())
    weights = sub["total_crossings_scaled"].clip(lower=1)
    mean_detour = float((sub["mean_detour_nm"] * weights).sum() / weights.sum())
    base_cf = _compute_counterfactual_metrics(
        crossings=annual_crossings,
        mean_detour_nm=mean_detour,
        realization_rate=realization_rate,
        cruise_tas_kts=cruise_tas_kts,
        jet_a_eur_per_kg=jet_a_eur_per_kg,
        kg_fuel_per_nm=kg_fuel_per_nm,
        co2_per_kg_fuel=co2_per_kg_fuel,
    )

    growth = traffic_growth_pct / 100.0
    fuel_esc = FUEL_REGIME_GROWTH[fuel_regime]
    saf_lifecycle_reduction = float(saf_lifecycle_reduction)

    yearly_series: list[dict[str, Any]] = []
    cum_crossings = 0
    cum_hours = 0.0
    cum_detour_nm = 0.0
    cum_fuel_t = 0.0
    cum_co2_gross_t = 0.0
    cum_co2_net_t = 0.0
    cum_cost_by_regime = {k: 0.0 for k in FUEL_REGIME_GROWTH}

    horizon_snapshots: dict[str, Any] = {}

    for yr_idx in range(1, 21):
        traffic_mult = (1.0 + growth) ** (yr_idx - 1)
        yr_crossings = int(round(annual_crossings * traffic_mult))
        yr_hours = base_cf["time_saved_hours_total"] * traffic_mult
        yr_detour_nm = base_cf["detour_nm_saved"] * traffic_mult
        yr_fuel_t = base_cf["fuel_saved_tonnes"] * traffic_mult
        yr_co2_gross_t = base_cf["co2_mitigated_tonnes"] * traffic_mult

        saf_share = get_saf_mandate_share(yr_idx)
        net_factor = 1.0 - (saf_share * saf_lifecycle_reduction)
        yr_co2_net_t = yr_co2_gross_t * net_factor

        cum_crossings += yr_crossings
        cum_hours += yr_hours
        cum_detour_nm += yr_detour_nm
        cum_fuel_t += yr_fuel_t
        cum_co2_gross_t += yr_co2_gross_t
        cum_co2_net_t += yr_co2_net_t

        yr_cost_selected = 0.0
        for reg_name, reg_rate in FUEL_REGIME_GROWTH.items():
            yr_cost = base_cf["cost_saved_eur"] * traffic_mult * ((1.0 + reg_rate) ** (yr_idx - 1))
            cum_cost_by_regime[reg_name] += yr_cost
            if reg_name == fuel_regime:
                yr_cost_selected = yr_cost

        row = {
            "year_index": yr_idx,
            "calendar_year": 2024 + yr_idx,
            "saf_mandate_pct": round(saf_share * 100.0, 1),
            "annual_crossings": yr_crossings,
            "annual_time_saved_hours": round(yr_hours, 1),
            "annual_fuel_saved_tonnes": round(yr_fuel_t, 1),
            "annual_co2_gross_tonnes": round(yr_co2_gross_t, 1),
            "annual_co2_net_tonnes": round(yr_co2_net_t, 1),
            "annual_cost_saved_eur": round(yr_cost_selected, 2),
            "cumulative_time_saved_hours": round(cum_hours, 1),
            "cumulative_fuel_saved_tonnes": round(cum_fuel_t, 1),
            "cumulative_co2_gross_tonnes": round(cum_co2_gross_t, 1),
            "cumulative_co2_net_tonnes": round(cum_co2_net_t, 1),
            "cumulative_cost_saved_eur": round(cum_cost_by_regime[fuel_regime], 2),
        }
        yearly_series.append(row)

        if yr_idx in (1, 5, 20):
            horizon_snapshots[f"{yr_idx}y"] = {
                "horizon_years": yr_idx,
                "cumulative_crossings": cum_crossings,
                "cumulative_time_saved_hours": round(cum_hours, 1),
                "cumulative_detour_nm_saved": round(cum_detour_nm, 1),
                "cumulative_fuel_saved_tonnes": round(cum_fuel_t, 1),
                "cumulative_co2_gross_tonnes": round(cum_co2_gross_t, 1),
                "cumulative_co2_net_tonnes": round(cum_co2_net_t, 1),
                "cumulative_cost_saved_eur": round(cum_cost_by_regime[fuel_regime], 2),
                "cumulative_cost_all_regimes_eur": {k: round(v, 2) for k, v in cum_cost_by_regime.items()},
            }

    return {
        "pair_id": pair_id,
        "realization_rate": realization_rate,
        "traffic_growth_pct": traffic_growth_pct,
        "fuel_regime": fuel_regime,
        "fuel_escalation_pct": round(fuel_esc * 100.0, 2),
        "cruise_tas_kts": cruise_tas_kts,
        "horizons": horizon_snapshots,
        "yearly_series": yearly_series,
    }


@router.get("/firs/{fir_id}/geometry")
def get_fir_geometry(
    fir_id: str,
    country: str | None = Query(default=None, description="Optional country name to highlight all FIRs in that country"),
) -> dict[str, Any]:
    """Return simplified GeoJSON FeatureCollection for a selected FIR, Country, or ALL ECAC FIRs."""
    centroids, geoms = _get_fir_centroids_and_geoms()
    df = build_or_load_boundary_cache()

    req = fir_id.strip().upper()
    target_firs: set[str] = set()
    adjacent_firs: set[str] = set()

    if country and country.strip().upper() != "ALL" and req in ("ALL", "COUNTRY"):
        country_map = _get_country_fir_sets(df)
        c_firs = country_map.get(country.strip(), set())
        if not c_firs:
            c_lower = country.strip().lower()
            for k, v in country_map.items():
                if k.lower() == c_lower:
                    c_firs = v
                    break
        target_firs = {fid for fid in c_firs if fid in geoms}
        if not target_firs:
            raise HTTPException(status_code=404, detail=f"No FIR geometry found for country '{country}'")
        if not df.empty:
            touching = df[(df["fir_a"].isin(target_firs)) | (df["fir_b"].isin(target_firs))]
            adjacent_firs = (set(touching["fir_a"].unique()) | set(touching["fir_b"].unique())) - target_firs
    elif req == "ALL":
        if not df.empty:
            target_firs = set(df["fir_a"].unique()) | set(df["fir_b"].unique())
        else:
            target_firs = set(geoms.keys())
    else:
        req_code = _normalize_fir_code(req)
        for fid in geoms:
            if fid.upper() == req or _normalize_fir_code(fid) == req_code:
                target_firs.add(fid)

        if not target_firs:
            raise HTTPException(status_code=404, detail=f"FIR geometry not found for '{fir_id}'")

        if not df.empty:
            touching = df[(df["fir_a"].isin(target_firs)) | (df["fir_b"].isin(target_firs))]
            adjacent_firs = (set(touching["fir_a"].unique()) | set(touching["fir_b"].unique())) - target_firs

    features: list[dict[str, Any]] = []
    for fid in sorted(target_firs | adjacent_firs):
        geom = geoms.get(fid)
        if geom is None:
            continue
        pt = centroids.get(fid)
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "fir_id": fid,
                    "fir_code": _normalize_fir_code(fid),
                    "role": "selected" if fid in target_firs else "adjacent",
                    "centroid_lat": pt[0] if pt else None,
                    "centroid_lon": pt[1] if pt else None,
                },
                "geometry": mapping(geom),
            }
        )

    return {
        "type": "FeatureCollection",
        "requested_fir": req,
        "features": features,
    }


def _date_to_period(date_str: str) -> str:
    clean = date_str.strip()
    if not re.match(r"^\d{4}-\d{2}-\d{2}$", clean):
        raise HTTPException(status_code=400, detail="Invalid date format. Expected YYYY-MM-DD.")
    period = clean[:4] + clean[5:7]
    if period not in CONTIGUOUS_12M_PERIODS:
        raise HTTPException(
            status_code=400,
            detail=f"Date '{clean}' maps to period '{period}', outside empirical baseline 2024-11-01 to 2025-10-31.",
        )
    return period


@router.get("/flights")
def list_boundary_flights_for_day(
    date: str = Query(default="2025-10-01", description="Flight date YYYY-MM-DD within 2024-11-01..2025-10-31"),
    country: str | None = Query(default=None),
    fir: str | None = Query(default=None),
    pair_id: str | None = Query(default=None, description="Specific boundary pair e.g. EGTTUIR__LFFFUIR"),
    adep: str | None = Query(default=None, description="Departure ICAO airport filter e.g. EGLL"),
    ades: str | None = Query(default=None, description="Arrival ICAO airport filter e.g. LFPG"),
    min_fl: float = Query(default=305.0, ge=0.0, le=500.0, description="Minimum flight level (FL305+ for FRA applicability)"),
    realization_rate: float = Query(default=0.85, ge=0.1, le=1.0),
    cruise_tas_kts: float = Query(default=DEFAULT_CRUISE_TAS_KTS, ge=250.0, le=550.0),
    kg_fuel_per_nm: float = Query(default=KG_FUEL_PER_NM_CRUISE, ge=0.5, le=15.0),
    co2_per_kg_fuel: float = Query(default=CO2_PER_KG_FUEL, ge=1.0, le=5.0),
    jet_a_eur_per_kg: float = Query(default=JET_A_PRICE_EUR_PER_KG, ge=0.1, le=5.0),
    limit: int = Query(default=80, ge=1, le=250),
) -> dict[str, Any]:
    """
    Query empirical flights on a selected day crossing a FIR, Country, or specific FIR-FIR boundary,
    filtered by FL305+ FRA applicability and optional ADEP/ADES.
    """
    period = _date_to_period(date)
    ds = FlightDataset(period=period)
    if not ds.has_fir_traversals():
        return {"date": date, "period": period, "min_fl": min_fl, "count": 0, "flights": []}

    df_cache = build_or_load_boundary_cache()
    target_firs: set[str] = set()
    if pair_id and pair_id.strip().upper() != "ALL":
        parts = [p.strip().upper() for p in pair_id.split("__")]
        if len(parts) != 2:
            raise HTTPException(status_code=400, detail=f"Invalid pair_id '{pair_id}'")
        fa, fb = parts[0], parts[1]
        pair_filter_sql = "((fir_id = ? AND next_fir_id = ?) OR (fir_id = ? AND next_fir_id = ?))"
        pair_params: list[Any] = [fa, fb, fb, fa]
    else:
        if fir and fir.strip().upper() != "ALL":
            f_up = fir.strip().upper()
            f_code = _normalize_fir_code(f_up)
            all_firs = set(df_cache["fir_a"].unique()) | set(df_cache["fir_b"].unique())
            target_firs = {x for x in all_firs if x.upper() == f_up or _normalize_fir_code(x) == f_code}
        elif country and country.strip().upper() != "ALL":
            cmap = _get_country_fir_sets(df_cache)
            target_firs = cmap.get(country.strip(), set())

        if target_firs:
            placeholders = ", ".join(["?"] * len(target_firs))
            pair_filter_sql = f"(fir_id IN ({placeholders}) OR next_fir_id IN ({placeholders}))"
            t_list = sorted(target_firs)
            pair_params = t_list + t_list
        else:
            pair_filter_sql = "1=1"
            pair_params = []

    airport_clauses = []
    airport_params: list[Any] = []
    if adep and adep.strip():
        airport_clauses.append("UPPER(f.adep) = ?")
        airport_params.append(adep.strip().upper())
    if ades and ades.strip():
        airport_clauses.append("UPPER(f.ades) = ?")
        airport_params.append(ades.strip().upper())
    airport_sql = (" AND " + " AND ".join(airport_clauses)) if airport_clauses else ""

    sql = f"""
        WITH day_flights AS (
            SELECT
                ectrl_id, adep, ades, adep_lat, adep_lon, ades_lat, ades_lon,
                ac_type, ac_operator, ac_reg, requested_fl,
                actual_off_block_time, actual_arrival_time,
                filed_off_block_time, filed_arrival_time,
                actual_distance_nm, actual_air_time_min, filed_air_time_min
            FROM flights
            WHERE CAST(actual_off_block_time AS DATE) = CAST(? AS DATE)
              AND actual_distance_nm IS NOT NULL
              AND actual_distance_nm > 30
              AND adep_lat IS NOT NULL
              AND ades_lat IS NOT NULL
              {airport_sql.replace('f.', '')}
        ),
        crossing_pairs AS (
            SELECT
                t.ectrl_id,
                t.fir_id,
                lead(t.fir_id) OVER (PARTITION BY t.ectrl_id ORDER BY t.seq_num) AS next_fir_id
            FROM flight_firs_actual t
            JOIN day_flights d ON t.ectrl_id = d.ectrl_id
            WHERE t.fir_id NOT LIKE 'TAXI%'
        ),
        matched_ids AS (
            SELECT
                ectrl_id,
                MIN(fir_id || ' <-> ' || next_fir_id) AS sample_crossing
            FROM crossing_pairs
            WHERE next_fir_id IS NOT NULL
              AND fir_id != next_fir_id
              AND next_fir_id NOT LIKE 'TAXI%'
              AND {pair_filter_sql}
            GROUP BY ectrl_id
        ),
        max_fl_tbl AS (
            SELECT
                t.ectrl_id,
                MAX(t.flight_level) AS max_actual_fl
            FROM trajectory_actual t
            JOIN matched_ids m ON t.ectrl_id = m.ectrl_id
            GROUP BY t.ectrl_id
        )
        SELECT
            d.*,
            m.sample_crossing,
            COALESCE(fl.max_actual_fl, d.requested_fl, 0) AS max_actual_fl
        FROM day_flights d
        JOIN matched_ids m ON d.ectrl_id = m.ectrl_id
        LEFT JOIN max_fl_tbl fl ON d.ectrl_id = fl.ectrl_id
        WHERE COALESCE(fl.max_actual_fl, d.requested_fl, 0) >= ?
        ORDER BY d.actual_distance_nm DESC
        LIMIT ?
    """
    params: list[Any] = [date] + airport_params + pair_params + [float(min_fl), int(limit)]
    res_df = ds.cursor.execute(sql, params).df()

    flights_out: list[dict[str, Any]] = []
    for _, r in res_df.iterrows():
        gcd_nm = float(haversine_nm(float(r["adep_lat"]), float(r["adep_lon"]), float(r["ades_lat"]), float(r["ades_lon"])))
        actual_nm = float(r["actual_distance_nm"])
        excess_nm = max(0.0, actual_nm - gcd_nm)
        fra_saved_nm = excess_nm * realization_rate
        fra_time_min = (fra_saved_nm / max(200.0, cruise_tas_kts)) * 60.0
        fra_fuel_kg = fra_saved_nm * kg_fuel_per_nm
        fra_co2_kg = fra_fuel_kg * co2_per_kg_fuel
        fra_cost_eur = fra_fuel_kg * jet_a_eur_per_kg

        flights_out.append(
            {
                "ectrl_id": int(r["ectrl_id"]),
                "period": period,
                "adep": str(r["adep"]),
                "ades": str(r["ades"]),
                "ac_type": str(r["ac_type"] or ""),
                "ac_operator": str(r["ac_operator"] or ""),
                "ac_reg": str(r["ac_reg"] or ""),
                "sample_crossing": str(r["sample_crossing"]),
                "requested_fl": int(r["requested_fl"]) if pd.notna(r["requested_fl"]) else 0,
                "max_actual_fl": int(round(float(r["max_actual_fl"]))),
                "fra_applicable": float(r["max_actual_fl"]) >= 305.0,
                "actual_off_block_time": str(r["actual_off_block_time"]),
                "actual_distance_nm": round(actual_nm, 1),
                "gcd_nm": round(gcd_nm, 1),
                "excess_nm": round(excess_nm, 1),
                "actual_air_time_min": round(float(r["actual_air_time_min"] or 0.0), 1),
                "filed_air_time_min": round(float(r["filed_air_time_min"] or 0.0), 1),
                "fra_saved_nm": round(fra_saved_nm, 1),
                "fra_time_saved_min": round(fra_time_min, 2),
                "fra_fuel_saved_kg": round(fra_fuel_kg, 1),
                "fra_co2_saved_kg": round(fra_co2_kg, 1),
                "fra_cost_saved_eur": round(fra_cost_eur, 2),
            }
        )

    return {
        "date": date,
        "period": period,
        "min_fl": min_fl,
        "realization_rate": realization_rate,
        "cruise_tas_kts": cruise_tas_kts,
        "count": len(flights_out),
        "flights": flights_out,
    }


def _compute_track_distance_nm(df_pts: pd.DataFrame) -> float:
    if len(df_pts) < 2:
        return 0.0
    total = 0.0
    lats = df_pts["latitude"].to_numpy()
    lons = df_pts["longitude"].to_numpy()
    for i in range(1, len(lats)):
        total += float(haversine_nm(float(lats[i - 1]), float(lons[i - 1]), float(lats[i]), float(lons[i])))
    return total


@router.get("/flights/{period}/{ectrl_id}")
def get_flight_fra_detail(
    period: str,
    ectrl_id: int,
    realization_rate: float = Query(default=0.85, ge=0.1, le=1.0),
    cruise_tas_kts: float = Query(default=DEFAULT_CRUISE_TAS_KTS, ge=250.0, le=550.0),
    kg_fuel_per_nm: float = Query(default=KG_FUEL_PER_NM_CRUISE, ge=0.5, le=15.0),
    co2_per_kg_fuel: float = Query(default=CO2_PER_KG_FUEL, ge=1.0, le=5.0),
    jet_a_eur_per_kg: float = Query(default=JET_A_PRICE_EUR_PER_KG, ge=0.1, le=5.0),
) -> dict[str, Any]:
    """Return raw & calculated Planned, Actual, and FRA Counterfactual data for a single flight."""
    if period not in CONTIGUOUS_12M_PERIODS:
        raise HTTPException(status_code=400, detail=f"Period '{period}' outside 202411-202510.")
    ds = FlightDataset(period=period)

    fl_df = ds.cursor.execute("SELECT * FROM flights WHERE ectrl_id = ?", [ectrl_id]).df()
    if fl_df.empty:
        raise HTTPException(status_code=404, detail=f"Flight {ectrl_id} not found in {period}.")
    f = fl_df.iloc[0]

    traj_actual = ds.cursor.execute(
        "SELECT seq_num, time_over, flight_level, latitude, longitude FROM trajectory_actual WHERE ectrl_id = ? ORDER BY seq_num",
        [ectrl_id],
    ).df()
    traj_planned = ds.cursor.execute(
        "SELECT seq_num, time_over, flight_level, latitude, longitude FROM trajectory_planned WHERE ectrl_id = ? ORDER BY seq_num",
        [ectrl_id],
    ).df()
    firs_actual = ds.cursor.execute(
        "SELECT seq_num, fir_id, entry_time, exit_time, dwell_min FROM flight_firs_actual WHERE ectrl_id = ? ORDER BY seq_num",
        [ectrl_id],
    ).df()
    firs_filed = ds.cursor.execute(
        "SELECT seq_num, fir_id, entry_time, exit_time, dwell_min FROM flight_firs_filed WHERE ectrl_id = ? ORDER BY seq_num",
        [ectrl_id],
    ).df()

    gcd_nm = float(haversine_nm(float(f["adep_lat"]), float(f["adep_lon"]), float(f["ades_lat"]), float(f["ades_lon"])))
    actual_nm = float(f["actual_distance_nm"] or _compute_track_distance_nm(traj_actual))
    planned_nm = _compute_track_distance_nm(traj_planned) or actual_nm
    max_actual_fl = int(round(float(traj_actual["flight_level"].max()))) if not traj_actual.empty else int(f["requested_fl"] or 0)
    max_planned_fl = int(round(float(traj_planned["flight_level"].max()))) if not traj_planned.empty else int(f["requested_fl"] or 0)

    excess_vs_gcd_nm = max(0.0, actual_nm - gcd_nm)
    fra_saved_nm = excess_vs_gcd_nm * realization_rate
    fra_ideal_nm = max(gcd_nm, actual_nm - fra_saved_nm)
    fra_time_saved_min = (fra_saved_nm / max(200.0, cruise_tas_kts)) * 60.0
    actual_air_time = float(f["actual_air_time_min"] or 0.0)
    filed_air_time = float(f["filed_air_time_min"] or 0.0)
    fra_ideal_air_time = max(0.0, actual_air_time - fra_time_saved_min)
    fra_fuel_kg = fra_saved_nm * kg_fuel_per_nm
    fra_co2_kg = fra_fuel_kg * co2_per_kg_fuel
    fra_cost_eur = fra_fuel_kg * jet_a_eur_per_kg

    def _serialize_firs(df_f: pd.DataFrame) -> list[dict[str, Any]]:
        return [
            {
                "seq_num": int(row["seq_num"]),
                "fir_id": str(row["fir_id"]),
                "entry_time": str(row["entry_time"]),
                "exit_time": str(row["exit_time"]),
                "dwell_min": round(float(row["dwell_min"] or 0.0), 1),
            }
            for _, row in df_f.iterrows()
        ]

    return {
        "flight": {
            "ectrl_id": int(f["ectrl_id"]),
            "period": period,
            "adep": str(f["adep"]),
            "ades": str(f["ades"]),
            "ac_type": str(f["ac_type"] or ""),
            "ac_operator": str(f["ac_operator"] or ""),
            "ac_reg": str(f["ac_reg"] or ""),
            "market_segment": str(f["market_segment"] or ""),
            "requested_fl": int(f["requested_fl"] or 0),
            "max_actual_fl": max_actual_fl,
            "fra_applicable": max_actual_fl >= 305,
            "filed_off_block_time": str(f["filed_off_block_time"]),
            "actual_off_block_time": str(f["actual_off_block_time"]),
            "filed_arrival_time": str(f["filed_arrival_time"]),
            "actual_arrival_time": str(f["actual_arrival_time"]),
            "dep_delay_min": round(float(f["dep_delay_min"] or 0.0), 1),
            "arr_delay_min": round(float(f["arr_delay_min"] or 0.0), 1),
        },
        "planned": {
            "distance_nm": round(planned_nm, 1),
            "air_time_min": round(filed_air_time, 1),
            "max_fl": max_planned_fl,
            "waypoint_count": int(len(traj_planned)),
            "total_fir_dwell_min": round(float(firs_filed["dwell_min"].sum()) if not firs_filed.empty else 0.0, 1),
            "fir_sequence": _serialize_firs(firs_filed),
        },
        "actual": {
            "distance_nm": round(actual_nm, 1),
            "air_time_min": round(actual_air_time, 1),
            "max_fl": max_actual_fl,
            "waypoint_count": int(len(traj_actual)),
            "total_fir_dwell_min": round(float(firs_actual["dwell_min"].sum()) if not firs_actual.empty else 0.0, 1),
            "fir_sequence": _serialize_firs(firs_actual),
        },
        "fra_counterfactual": {
            "realization_rate": realization_rate,
            "cruise_tas_kts": cruise_tas_kts,
            "gcd_nm": round(gcd_nm, 1),
            "excess_vs_gcd_nm": round(excess_vs_gcd_nm, 1),
            "fra_distance_saved_nm": round(fra_saved_nm, 1),
            "fra_ideal_distance_nm": round(fra_ideal_nm, 1),
            "fra_time_saved_min": round(fra_time_saved_min, 2),
            "fra_ideal_air_time_min": round(fra_ideal_air_time, 1),
            "fra_fuel_saved_kg": round(fra_fuel_kg, 1),
            "fra_co2_saved_kg": round(fra_co2_kg, 1),
            "fra_cost_saved_eur": round(fra_cost_eur, 2),
        },
    }
