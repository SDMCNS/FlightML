"""
Batch Runner for ATC Digital Twin 4D Trajectory Rebuilds.
Sequentially executes full Pan-European 4D trajectory reconstruction across
Eurocontrol cycles for 2024, 2025, and the synthetic demo_1m dataset.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from flightml.data.dataset import FlightDataset
from flightml.sim.atc_digital_twin import (
    DIGITAL_TWIN_DIR,
    run_digital_twin_simulation,
)

TARGET_PERIODS = [
    "demo_1m",
    "202402",
    "202406",
    "202410",
    "202411",
    "202412",
    "202501",
    "202502",
    "202503",
    "202504",
    "202505",
    "202506",
    "202508",
    "202509",
    "202510",
]

LOG_FILE = DIGITAL_TWIN_DIR / "batch_atc_twin.log"


def setup_logger() -> logging.Logger:
    DIGITAL_TWIN_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("atc_twin_batch")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return logger


def is_period_already_completed(period: str) -> bool:
    sum_file = DIGITAL_TWIN_DIR / f"atc_twin_summary_{period}.json"
    pq_file = DIGITAL_TWIN_DIR / f"atc_twin_{period}.parquet"
    if not sum_file.exists() or not pq_file.exists():
        return False
    try:
        with open(sum_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        # Verify it has evaluated a realistic number of flights (not a 3-flight test)
        count = data.get("total_flights_evaluated", 0)
        return count >= 10000
    except Exception:
        return False


def run_batch_pipeline() -> None:
    logger = setup_logger()
    logger.info("=" * 80)
    logger.info("✈️ FlightML ATC Digital Twin: Multi-Period Batch Processing Engine Initiated")
    logger.info(f"Queue: {len(TARGET_PERIODS)} periods to process: {', '.join(TARGET_PERIODS)}")
    logger.info(f"PID: {os.getpid()} | Working Directory: {os.getcwd()}")
    logger.info("=" * 80)

    start_time_all = time.time()
    completed_count = 0
    skipped_count = 0
    failed_count = 0

    for idx, period in enumerate(TARGET_PERIODS, start=1):
        logger.info("-" * 80)
        logger.info(f"[{idx}/{len(TARGET_PERIODS)}] Processing period: {period}")

        if is_period_already_completed(period):
            sum_file = DIGITAL_TWIN_DIR / f"atc_twin_summary_{period}.json"
            with open(sum_file, "r", encoding="utf-8") as f:
                c = json.load(f).get("total_flights_evaluated", 0)
            logger.info(f"✓ Period {period} is already complete ({c:,} flights evaluated). Skipping.")
            skipped_count += 1
            continue

        p_start = time.time()
        try:
            logger.info(f"Initializing FlightDataset for period '{period}'...")
            ds = FlightDataset(period=period)

            # Log flight count
            flt_count_df = ds.query("SELECT COUNT(*) AS n FROM flights")
            total_flights = int(flt_count_df.iloc[0]["n"]) if not flt_count_df.empty else 0
            logger.info(f"Loaded {total_flights:,} total flights for period {period}.")

            last_logged_time = [time.time()]

            def on_progress(done: int, total: int, msg: str) -> None:
                now = time.time()
                # Log every 25,000 flights or 60 seconds
                if done % 25000 == 0 or done == total or (now - last_logged_time[0]) >= 60.0:
                    last_logged_time[0] = now
                    pct = (done / max(1, total)) * 100.0
                    elapsed = now - p_start
                    fps = done / max(0.1, elapsed)
                    rem_sec = (total - done) / max(0.1, fps) if done < total else 0.0
                    logger.info(
                        f"[{period}] Progress: {done:,}/{total:,} ({pct:.1f}%) | "
                        f"Speed: {fps:.1f} flights/s | "
                        f"Elapsed: {elapsed/60.0:.1f}m | "
                        f"ETA: {rem_sec/60.0:.1f}m"
                    )

            logger.info(f"Starting 4D trajectory reconstruction simulation for {period}...")
            metrics_df, trajs_df, summary = run_digital_twin_simulation(
                dataset=ds,
                period=period,
                progress_callback=on_progress,
            )

            p_elapsed = time.time() - p_start
            logger.info(
                f"✓ Successfully completed period {period} in {p_elapsed/60.0:.1f} minutes "
                f"({summary.total_flights_evaluated:,} flights). Saved to Parquet/JSON."
            )
            logger.info(
                f"  Summary: Air time saved: {summary.total_air_time_saved_min:,.0f}m | "
                f"Fuel saved: {summary.total_fuel_saved_kg/1000.0:,.1f}t | "
                f"Economic benefit: €{summary.total_economic_benefit_eur:,.2f}"
            )
            completed_count += 1

            # Explicitly cleanup dataset and duckdb connections to free RAM
            try:
                ds.con.close()
            except Exception:
                pass
            del ds, metrics_df, trajs_df, summary
            gc.collect()

        except Exception as e:
            failed_count += 1
            logger.exception(f"✗ Error processing period {period}: {e}")
            gc.collect()

    total_wall_time = time.time() - start_time_all
    logger.info("=" * 80)
    logger.info(
        f"🏁 Batch run finished in {total_wall_time/3600.0:.2f} hours. "
        f"Completed: {completed_count}, Skipped: {skipped_count}, Failed: {failed_count}"
    )
    logger.info("=" * 80)


if __name__ == "__main__":
    run_batch_pipeline()
