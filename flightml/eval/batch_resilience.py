"""
FlightML Batch Resilience Pre-Generation Engine.

Precomputes terrestrial navigation (DME) and surveillance (Radar) resilience
and rationalization analyses in batch across all sovereign ECAC Flight Information
Regions (FIRs) and performance standards (RNAV 5, RNAV 2, RNAV 1, RNP 1, VIEW 1, VIEW 2, VIEW 3).

Key Capabilities:
1. Batch generation across all sovereign ECAC FIRs with progress tracking.
2. Dual serialization: saves high-performance Pickle caches (.pkl) for instant sub-millisecond
   dashboard loading (<10ms) alongside standalone HTML reports and configuration JSON files.
3. Resilient incremental execution: skips combinations already cached unless `force=True`.
4. High-efficiency precomputation: minimizes redundant database queries and memory allocation.
5. What-if separation: precomputed ideal baselines allow the dashboard and sandbox to dynamically
   evaluate only custom simulated outage options on-demand.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable

from flightml.data.dataset import FlightDataset
from flightml.eval.dme_ecac_pipeline import (
    get_ranked_ecac_firs,
    record_network_evaluation,
    OUTCOMES_JSONL_PATH,
)
from flightml.eval.dme_permutations import (
    simulate_dme_permutations,
    generate_dme_resilience_html_report,
    save_dme_resilience_analysis,
    has_cached_dme_resilience_analysis,
    DME_ANALYSES_DIR,
)
from flightml.eval.radar_ecac_pipeline import (
    get_ranked_radar_firs,
    record_radar_network_evaluation,
    RADAR_OUTCOMES_JSONL_PATH,
)
from flightml.eval.radar_permutations import (
    simulate_radar_permutations,
    generate_radar_resilience_html_report,
    save_radar_resilience_analysis,
    has_cached_radar_resilience_analysis,
    RADAR_ANALYSES_DIR,
)
from flightml.eval.ecac_station_rationalization import (
    get_ecac_rationalization_report,
    DME_ANNUAL_COST_SAVINGS_EUR,
    RADAR_ANNUAL_COST_SAVINGS_EUR,
)

logger = logging.getLogger(__name__)

ALL_DME_STANDARDS = ["RNAV_5", "RNAV_2", "RNAV_1", "RNP_1"]
ALL_RADAR_STANDARDS = ["VIEW_1", "VIEW_2", "VIEW_3"]


def precompute_dme_resilience_batch(
    dataset: FlightDataset | None = None,
    period: str = "202507",
    standards: list[str] | None = None,
    firs: list[str] | None = None,
    max_firs: int | None = None,
    max_permutations: int = 15,
    force: bool = False,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """
    Precompute DME resilience analyses in batch for all specified ECAC FIRs and standards.

    Returns summary dictionary with computed and cached counts.
    """
    ds = dataset or FlightDataset(period=period)
    target_standards = standards or ALL_DME_STANDARDS
    ranked_firs = get_ranked_ecac_firs(ds, period=period)

    if firs:
        fir_set = set(f.upper() for f in firs)
        ranked_firs = [rf for rf in ranked_firs if rf["fir_id"].upper() in fir_set]

    if max_firs and max_firs > 0:
        ranked_firs = ranked_firs[:max_firs]

    total_tasks = len(ranked_firs) * len(target_standards)
    task_idx = 0
    computed_count = 0
    skipped_count = 0
    errors: list[dict[str, str]] = []

    start_time = time.perf_counter()

    for fir_item in ranked_firs:
        fid = fir_item["fir_id"]
        fname = fir_item["fir_name"]

        for std in target_standards:
            task_idx += 1
            std_clean = std.upper().replace("-", "_").replace(" ", "_")
            desc = f"DME: {fid} [{std_clean}]"

            if progress_callback:
                progress_callback(task_idx, total_tasks, desc)

            # Check if already cached
            if not force and has_cached_dme_resilience_analysis(fid, std_clean, period):
                skipped_count += 1
                continue

            try:
                analysis = simulate_dme_permutations(
                    dataset=ds,
                    fir_id=fid,
                    period=period,
                    target_standard=std_clean,
                    max_permutations=max_permutations,
                    enable_cross_border_cascading=True,
                )

                # Persist pickle analysis for instant dashboard loading
                save_dme_resilience_analysis(analysis)

                # Generate standalone HTML report
                out_dir = Path("data/reports/dme_resilience")
                out_dir.mkdir(parents=True, exist_ok=True)
                rep_file = out_dir / f"dme_resilience_{fid}_{std_clean}_{period}.html"
                generate_dme_resilience_html_report(analysis, output_path=rep_file, dataset=ds)

                # Persist configuration JSON for sandbox
                cfg_dir = out_dir / "configurations"
                cfg_dir.mkdir(parents=True, exist_ok=True)
                cfg_file = cfg_dir / f"{fid}_{std_clean}_{period}.json"
                opt = analysis.optimal_permutation
                import json
                with open(cfg_file, "w", encoding="utf-8") as f:
                    json.dump({
                        "fir_id": fid,
                        "fir_name": fname,
                        "period": period,
                        "system_type": "DME",
                        "target_standard": std_clean,
                        "baseline_station_count": analysis.baseline_station_count,
                        "optimal_permutation_id": opt.permutation_id if opt else None,
                        "optimal_permutation_name": opt.name if opt else None,
                        "optimal_active_station_ids": list(opt.active_station_ids) if opt else [],
                        "decommissioned_station_ids": list(opt.disabled_station_ids) if opt else [],
                    }, f, indent=2)

                # Log outcome to persistent JSONL
                sim = analysis.traffic_simulation
                act_cnt = opt.active_count if opt else analysis.baseline_station_count
                dis_cnt = analysis.baseline_station_count - act_cnt
                rec = {
                    "period": period,
                    "target_standard": std_clean,
                    "fir_id": fid,
                    "fir_name": fname,
                    "rank_by_traffic": fir_item.get("rank", 1),
                    "traffic_monthly_moves": fir_item.get("traffic_moves", analysis.traffic_month_total),
                    "baseline_dmes": analysis.baseline_station_count,
                    "optimal_active_dmes": act_cnt,
                    "decommissioned_dmes": dis_cnt,
                    "equipment_reduction_pct": round((dis_cnt / max(1, analysis.baseline_station_count)) * 100.0, 1),
                    "coverage_compliance_pct": opt.coverage_coverable_pct if opt else 100.0,
                    "degraded_airports_count": opt.degraded_airports_count if opt else 0,
                    "daily_net_savings_eur": abs(opt.windows["24h"].net_economic_impact_eur) if opt and opt.windows["24h"].net_economic_impact_eur < 0 else 0.0,
                    "annual_savings_eur": dis_cnt * DME_ANNUAL_COST_SAVINGS_EUR,
                    "primary_delay_minutes": sim.total_primary_delay_min if sim else 0.0,
                    "reactionary_delay_minutes": sim.total_reactionary_delay_min if sim else 0.0,
                    "cancellation_risks_count": sim.cancellation_risk_count if sim else 0,
                    "crew_fdp_timeouts_count": sim.crew_fdp_timeouts_count if sim else 0,
                    "fir_report_path": rep_file.name,
                }
                record_network_evaluation(rec)
                computed_count += 1

            except Exception as e:
                logger.warning(f"Error computing DME resilience for {fid} ({std_clean}): {e}")
                errors.append({"fir_id": fid, "standard": std_clean, "error": str(e)})

    elapsed_s = round(time.perf_counter() - start_time, 2)
    return {
        "system": "DME",
        "period": period,
        "total_tasks": total_tasks,
        "computed_count": computed_count,
        "skipped_count": skipped_count,
        "error_count": len(errors),
        "errors": errors,
        "elapsed_seconds": elapsed_s,
    }


def precompute_radar_resilience_batch(
    dataset: FlightDataset | None = None,
    period: str = "202507",
    standards: list[str] | None = None,
    firs: list[str] | None = None,
    max_firs: int | None = None,
    max_permutations: int = 15,
    force: bool = False,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """
    Precompute Radar surveillance resilience analyses in batch for all disclosed radar FIRs and standards.

    Returns summary dictionary with computed and cached counts.
    """
    ds = dataset or FlightDataset(period=period)
    target_standards = standards or ALL_RADAR_STANDARDS
    ranked_firs = get_ranked_radar_firs(ds, period=period)

    if firs:
        fir_set = set(f.upper() for f in firs)
        ranked_firs = [rf for rf in ranked_firs if rf["fir_id"].upper() in fir_set]

    if max_firs and max_firs > 0:
        ranked_firs = ranked_firs[:max_firs]

    total_tasks = len(ranked_firs) * len(target_standards)
    task_idx = 0
    computed_count = 0
    skipped_count = 0
    errors: list[dict[str, str]] = []

    start_time = time.perf_counter()

    for fir_item in ranked_firs:
        fid = fir_item["fir_id"]
        fname = fir_item["fir_name"]

        for std in target_standards:
            task_idx += 1
            std_clean = std.upper().replace("-", "_").replace(" ", "_")
            desc = f"RADAR: {fid} [{std_clean}]"

            if progress_callback:
                progress_callback(task_idx, total_tasks, desc)

            # Check if already cached
            if not force and has_cached_radar_resilience_analysis(fid, std_clean, period):
                skipped_count += 1
                continue

            try:
                analysis = simulate_radar_permutations(
                    dataset=ds,
                    fir_id=fid,
                    period=period,
                    target_standard=std_clean,
                    max_permutations=max_permutations,
                    enable_cross_border_cascading=True,
                )

                # Persist pickle analysis for instant dashboard loading
                save_radar_resilience_analysis(analysis)

                # Generate standalone HTML report
                out_dir = Path("data/reports/radar_resilience")
                out_dir.mkdir(parents=True, exist_ok=True)
                rep_file = out_dir / f"radar_resilience_{fid}_{std_clean}_{period}.html"
                generate_radar_resilience_html_report(analysis, output_path=rep_file, dataset=ds)

                # Persist configuration JSON for sandbox
                cfg_dir = out_dir / "configurations"
                cfg_dir.mkdir(parents=True, exist_ok=True)
                cfg_file = cfg_dir / f"{fid}_{std_clean}_{period}.json"
                opt = analysis.optimal_permutation
                import json
                with open(cfg_file, "w", encoding="utf-8") as f:
                    json.dump({
                        "fir_id": fid,
                        "fir_name": fname,
                        "period": period,
                        "system_type": "RADAR",
                        "target_standard": std_clean,
                        "baseline_station_count": analysis.baseline_station_count,
                        "optimal_permutation_id": opt.permutation_id if opt else None,
                        "optimal_permutation_name": opt.name if opt else None,
                        "optimal_active_station_ids": list(opt.active_station_ids) if opt else [],
                        "decommissioned_station_ids": list(opt.disabled_station_ids) if opt else [],
                    }, f, indent=2)

                # Log outcome to persistent JSONL
                sim = analysis.traffic_simulation
                act_cnt = opt.active_count if opt else analysis.baseline_station_count
                dis_cnt = analysis.baseline_station_count - act_cnt
                rec = {
                    "period": period,
                    "target_standard": std_clean,
                    "fir_id": fid,
                    "fir_name": fname,
                    "rank_by_traffic": fir_item.get("rank", 1),
                    "traffic_monthly_moves": fir_item.get("traffic_moves", analysis.traffic_month_total),
                    "baseline_radars": analysis.baseline_station_count,
                    "optimal_active_radars": act_cnt,
                    "decommissioned_radars": dis_cnt,
                    "equipment_reduction_pct": round((dis_cnt / max(1, analysis.baseline_station_count)) * 100.0, 1),
                    "coverage_compliance_pct": opt.coverage_coverable_pct if opt else 100.0,
                    "degraded_airports_count": opt.degraded_airports_count if opt else 0,
                    "daily_net_savings_eur": abs(opt.windows["24h"].net_economic_impact_eur) if opt and opt.windows["24h"].net_economic_impact_eur < 0 else 0.0,
                    "annual_savings_eur": dis_cnt * RADAR_ANNUAL_COST_SAVINGS_EUR,
                    "primary_delay_minutes": sim.total_primary_delay_min if sim else 0.0,
                    "reactionary_delay_minutes": sim.total_reactionary_delay_min if sim else 0.0,
                    "cancellation_risks_count": sim.cancellation_risk_count if sim else 0,
                    "crew_fdp_timeouts_count": sim.crew_fdp_timeouts_count if sim else 0,
                    "fir_report_path": rep_file.name,
                }
                record_radar_network_evaluation(rec)
                computed_count += 1

            except Exception as e:
                logger.warning(f"Error computing Radar resilience for {fid} ({std_clean}): {e}")
                errors.append({"fir_id": fid, "standard": std_clean, "error": str(e)})

    elapsed_s = round(time.perf_counter() - start_time, 2)
    return {
        "system": "RADAR",
        "period": period,
        "total_tasks": total_tasks,
        "computed_count": computed_count,
        "skipped_count": skipped_count,
        "error_count": len(errors),
        "errors": errors,
        "elapsed_seconds": elapsed_s,
    }


def precompute_rationalization_batch(
    dataset: FlightDataset | None = None,
    period: str = "202507",
    systems: list[str] | None = None,
    firs: list[str] | None = None,
    max_firs: int | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """
    Precompute static ECAC rationalization coverage reports across FIRs.
    Leverages `@disk_cache` so subsequent loads on the dashboard are instantaneous.
    """
    ds = dataset or FlightDataset(period=period)
    target_systems = systems or ["DME", "RADAR"]
    start_time = time.perf_counter()
    computed = 0

    dme_views = ["RNAV_5", "RNAV_2", "RNAV_1", "RNP_1"]
    radar_views = ["VIEW_1", "VIEW_2", "VIEW_3"]

    tasks: list[tuple[str, str, str]] = []

    for sys_type in target_systems:
        views = dme_views if sys_type == "DME" else radar_views
        fir_items = get_ranked_ecac_firs(ds, period=period) if sys_type == "DME" else get_ranked_radar_firs(ds, period=period)
        if firs:
            fir_set = set(f.upper() for f in firs)
            fir_items = [f for f in fir_items if f["fir_id"].upper() in fir_set]
        if max_firs and max_firs > 0:
            fir_items = fir_items[:max_firs]

        for fi in fir_items:
            for v in views:
                tasks.append((sys_type, v, fi["fir_id"]))

    total = len(tasks)
    for idx, (sys_type, view, fid) in enumerate(tasks, start=1):
        if progress_callback:
            progress_callback(idx, total, f"Rationalization: {sys_type} {fid} [{view}]")
        try:
            get_ecac_rationalization_report(
                ds,
                station_type=sys_type,  # type: ignore[arg-type]
                active_view=view,  # type: ignore[arg-type]
                target_fir=fid,
            )
            computed += 1
        except Exception as e:
            logger.warning(f"Error precomputing rationalization for {sys_type} {fid} ({view}): {e}")

    return {
        "total_tasks": total,
        "computed_count": computed,
        "elapsed_seconds": round(time.perf_counter() - start_time, 2),
    }


def run_full_batch_precompute(
    dataset: FlightDataset | None = None,
    period: str = "202507",
    systems: str = "all",
    firs: list[str] | None = None,
    max_firs: int | None = None,
    max_permutations: int = 15,
    force: bool = False,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """
    Run full batch pre-generation across DME and Radar resilience options.
    """
    ds = dataset or FlightDataset(period=period)
    sys_lower = systems.lower()
    results: dict[str, Any] = {}

    if sys_lower in ("all", "dme"):
        logger.info(f"Starting DME batch resilience precomputation for period {period}...")
        results["dme"] = precompute_dme_resilience_batch(
            dataset=ds,
            period=period,
            firs=firs,
            max_firs=max_firs,
            max_permutations=max_permutations,
            force=force,
            progress_callback=progress_callback,
        )

    if sys_lower in ("all", "radar"):
        logger.info(f"Starting Radar batch resilience precomputation for period {period}...")
        results["radar"] = precompute_radar_resilience_batch(
            dataset=ds,
            period=period,
            firs=firs,
            max_firs=max_firs,
            max_permutations=max_permutations,
            force=force,
            progress_callback=progress_callback,
        )

    return results
