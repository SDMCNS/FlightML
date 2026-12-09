"""
Slow-Caller Synoptic METAR Weather Harvester for Weather-Impacted Flights.

1. Scans FlightML's ATC Digital Twin weather-impacted flights (`adep_weather_impacted`
   and `ades_weather_impacted`) across all available periods.
2. Builds master lists of unique ICAO airports and `(ICAO, date)` pairs flagged as weather,
   and reports the exact number of 00:00 / 06:00 / 12:00 / 18:00 UTC synoptic METARs
   and HTTP API calls needed (accounting for existing `.cache/weather/` & checkpoints).
3. When `--execute` is passed, slowly fetches missing airport-days into a local
   repository (`data/weather_repo/synoptic_metars.parquet`) with polite rate-limiting,
   automatic checkpointing, and seamless resume on failure or interruption.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from flightml.config import DATA_DIR, WEATHER_CACHE_DIR
from flightml.data.dataset import FlightDataset
from flightml.geo.fra_boundary_engine import ECAC_PREFIXES
from flightml.weather.metar_client import MetarClient

DIGITAL_TWIN_DIR = DATA_DIR / "digital_twin"
DEFAULT_REPO_DIR = DATA_DIR / "weather_repo"
SYNOPTIC_HOURS = (0, 6, 12, 18)


def discover_twin_periods(twin_dir: Path = DIGITAL_TWIN_DIR) -> list[str]:
    if not twin_dir.exists():
        return []
    out: list[str] = []
    for p in sorted(twin_dir.glob("atc_twin_[0-9]*.parquet")):
        if "trajectories" in p.name:
            continue
        if p.stat().st_size > 1_000_000:
            out.append(p.stem.replace("atc_twin_", ""))
    return out


def build_master_weather_lists(
    periods: list[str] | None = None,
    repo_dir: Path = DEFAULT_REPO_DIR,
    ecac_only: bool = True,
) -> dict[str, Any]:
    """
    Scan weather-tagged flights across ATC Digital Twin datasets and generate:
      - master_airports.json
      - master_airport_days.csv
    Returns plan summary including total synoptic METAR slots and API calls needed.
    """
    target_periods = periods or discover_twin_periods()
    if not target_periods:
        raise RuntimeError("No full ATC Digital Twin Parquet files found in data/digital_twin/.")

    ecac_sql = ", ".join(f"'{x}'" for x in sorted(ECAC_PREFIXES))
    ecac_filter_adep = f"AND SUBSTR(UPPER(t.adep), 1, 2) IN ({ecac_sql})" if ecac_only else ""
    ecac_filter_ades = f"AND SUBSTR(UPPER(t.ades), 1, 2) IN ({ecac_sql})" if ecac_only else ""

    pair_counts: dict[tuple[str, str], int] = {}
    total_weather_flights = 0

    for p in target_periods:
        twin_path = DIGITAL_TWIN_DIR / f"atc_twin_{p}.parquet"
        if not twin_path.exists():
            continue
        src = str(twin_path).replace("\\", "/")
        ds = FlightDataset(period=p)

        # Count weather-tagged flights in this period
        cnt_df = ds.cursor.execute(
            f"SELECT COUNT(*) AS n FROM '{src}' WHERE adep_weather_impacted OR ades_weather_impacted"
        ).df()
        total_weather_flights += int(cnt_df.iloc[0]["n"])

        # Extract (icao, date) pairs for ADEP and ADES weather-impacted flights
        sql = f"""
            WITH dep_days AS (
                SELECT
                    UPPER(t.adep) AS icao,
                    STRFTIME(CAST(COALESCE(f.actual_off_block_time, f.filed_off_block_time) AS TIMESTAMP), '%Y-%m-%d') AS wx_date,
                    COUNT(*) AS n_flights
                FROM '{src}' t
                JOIN flights f ON t.ectrl_id = f.ectrl_id
                WHERE t.adep_weather_impacted
                  AND COALESCE(f.actual_off_block_time, f.filed_off_block_time) IS NOT NULL
                  {ecac_filter_adep}
                GROUP BY 1, 2
            ),
            arr_days AS (
                SELECT
                    UPPER(t.ades) AS icao,
                    STRFTIME(CAST(COALESCE(f.actual_arrival_time, f.filed_arrival_time) AS TIMESTAMP), '%Y-%m-%d') AS wx_date,
                    COUNT(*) AS n_flights
                FROM '{src}' t
                JOIN flights f ON t.ectrl_id = f.ectrl_id
                WHERE t.ades_weather_impacted
                  AND COALESCE(f.actual_arrival_time, f.filed_arrival_time) IS NOT NULL
                  {ecac_filter_ades}
                GROUP BY 1, 2
            )
            SELECT icao, wx_date, SUM(n_flights) AS n_flights
            FROM (SELECT * FROM dep_days UNION ALL SELECT * FROM arr_days)
            WHERE icao IS NOT NULL AND wx_date IS NOT NULL
            GROUP BY icao, wx_date
        """
        df_pairs = ds.cursor.execute(sql).df()
        for _, r in df_pairs.iterrows():
            key = (str(r["icao"]), str(r["wx_date"]))
            pair_counts[key] = pair_counts.get(key, 0) + int(r["n_flights"])

    rows = [
        {"icao": icao, "date": dt, "weather_flights": cnt}
        for (icao, dt), cnt in sorted(pair_counts.items())
    ]
    days_df = pd.DataFrame(rows)
    airports = sorted({icao for (icao, _) in pair_counts})

    repo_dir.mkdir(parents=True, exist_ok=True)
    (repo_dir / "master_airports.json").write_text(json.dumps(airports, indent=2), encoding="utf-8")
    days_df.to_csv(repo_dir / "master_airport_days.csv", index=False)

    # Check already-completed checkpoints & local .cache/weather/ Parquet files
    ckpt_path = repo_dir / "checkpoint.json"
    completed_keys: set[str] = set()
    if ckpt_path.exists():
        try:
            completed_keys = set(json.loads(ckpt_path.read_text(encoding="utf-8")).get("completed", []))
        except Exception:
            completed_keys = set()

    client = MetarClient()
    cached_days = 0
    remaining_items: list[tuple[str, str]] = []
    for icao, dt in sorted(pair_counts):
        key = f"{icao}_{dt}"
        if key in completed_keys:
            cached_days += 1
            continue
        start_dt = datetime.strptime(dt, "%Y-%m-%d")
        cache_file = client._get_cache_path(icao, start_dt, start_dt + timedelta(days=1))
        if cache_file.exists():
            cached_days += 1
        else:
            remaining_items.append((icao, dt))

    return {
        "periods_scanned": target_periods,
        "total_weather_flights": total_weather_flights,
        "unique_airports": len(airports),
        "unique_airport_days": len(rows),
        "synoptic_metars_total": len(rows) * len(SYNOPTIC_HOURS),
        "already_cached_or_checkpointed_days": cached_days,
        "api_calls_needed": len(remaining_items),
        "remaining_items": remaining_items,
        "airports_file": str(repo_dir / "master_airports.json"),
        "days_file": str(repo_dir / "master_airport_days.csv"),
    }


def extract_synoptic_metars_for_day(
    df_day: pd.DataFrame,
    icao: str,
    date_str: str,
    tolerance_min: int = 90,
) -> list[dict[str, Any]]:
    """Extract the closest METAR to 00:00, 06:00, 12:00, and 18:00 UTC for (icao, date_str)."""
    if df_day.empty:
        return []
    time_col = "timestamp" if "timestamp" in df_day.columns else ("valid_time" if "valid_time" in df_day.columns else None)
    if time_col is None:
        return []

    df = df_day.copy()
    df["_dt"] = pd.to_datetime(df[time_col], errors="coerce", utc=True).dt.tz_localize(None)
    df = df.dropna(subset=["_dt"])
    if df.empty:
        return []

    base_dt = datetime.strptime(date_str, "%Y-%m-%d")
    records: list[dict[str, Any]] = []
    for hr in SYNOPTIC_HOURS:
        target = base_dt + timedelta(hours=hr)
        diffs = (df["_dt"] - pd.Timestamp(target)).abs().dt.total_seconds() / 60.0
        idx = diffs.idxmin()
        min_diff = float(diffs.loc[idx])
        if min_diff > tolerance_min:
            continue
        row = df.loc[idx]
        records.append(
            {
                "icao": icao,
                "date": date_str,
                "synoptic_hour_utc": hr,
                "target_time": target.strftime("%Y-%m-%d %H:%M:%S"),
                "valid_time": str(row.get(time_col)),
                "offset_min": round(min_diff, 1),
                "flight_category": str(row.get("flight_category") or ""),
                "temp_c": row.get("temp_c"),
                "dewpoint_c": row.get("dewpoint_c"),
                "wind_dir_deg": row.get("wind_dir_deg"),
                "wind_speed_kts": row.get("wind_speed_kts"),
                "wind_gust_kts": row.get("wind_gust_kts"),
                "visibility_sm": row.get("visibility_sm"),
                "ceiling_ft": row.get("ceiling_ft"),
                "raw_metar": str(row.get("raw_metar") or ""),
            }
        )
    return records


def run_harvest(
    plan: dict[str, Any],
    repo_dir: Path = DEFAULT_REPO_DIR,
    delay_sec: float = 2.5,
    checkpoint_every: int = 1,
    max_calls: int | None = None,
    client: MetarClient | None = None,
) -> dict[str, Any]:
    """
    Slowly harvest synoptic METARs for all `(icao, date)` items in `master_airport_days.csv`,
    checkpointing the last successful call after every call and flushing Parquet cleanly on exit/failure.
    """
    metar_client = client or MetarClient()
    days_df = pd.read_csv(repo_dir / "master_airport_days.csv")
    ckpt_path = repo_dir / "checkpoint.json"
    out_parquet = repo_dir / "synoptic_metars.parquet"

    completed: set[str] = set()
    last_completed: str | None = None
    if ckpt_path.exists():
        try:
            ckpt_data = json.loads(ckpt_path.read_text(encoding="utf-8"))
            completed = set(ckpt_data.get("completed", []))
            last_completed = ckpt_data.get("last_completed")
        except Exception:
            completed = set()

    existing_records: list[dict[str, Any]] = []
    if out_parquet.exists():
        existing_records = pd.read_parquet(out_parquet).to_dict(orient="records")

    new_records: list[dict[str, Any]] = []
    http_calls_made = 0
    processed_since_parquet_flush = 0

    def _write_checkpoint() -> None:
        ckpt_path.write_text(
            json.dumps(
                {
                    "last_completed": last_completed,
                    "completed": sorted(completed),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def _flush_parquet() -> None:
        if new_records:
            combined = existing_records + new_records
            pd.DataFrame(combined).to_parquet(out_parquet, index=False)
            existing_records.extend(new_records)
            new_records.clear()

    try:
        for _, r in days_df.iterrows():
            icao = str(r["icao"])
            dt_str = str(r["date"])
            key = f"{icao}_{dt_str}"
            if key in completed:
                continue

            if max_calls is not None and http_calls_made >= max_calls:
                break

            start_dt = datetime.strptime(dt_str, "%Y-%m-%d")
            end_dt = start_dt + timedelta(days=1)
            was_cached = metar_client._get_cache_path(icao, start_dt, end_dt).exists()

            if not was_cached and http_calls_made > 0 and delay_sec > 0:
                time.sleep(delay_sec)

            df_day = metar_client.fetch_station_metars(icao, start_dt, end_dt)
            if not was_cached:
                http_calls_made += 1

            syn_rows = extract_synoptic_metars_for_day(df_day, icao, dt_str)
            new_records.extend(syn_rows)
            completed.add(key)
            last_completed = key
            processed_since_parquet_flush += 1

            if checkpoint_every <= 1 or processed_since_parquet_flush >= checkpoint_every:
                _write_checkpoint()
            if processed_since_parquet_flush >= 25:
                _flush_parquet()
                processed_since_parquet_flush = 0
                print(f"[Progress] {len(completed)}/{len(days_df)} airport-days done (last: {last_completed}, {http_calls_made} HTTP calls)...")
    finally:
        _flush_parquet()
        _write_checkpoint()

    return {
        "last_completed": last_completed,
        "completed_airport_days": len(completed),
        "total_airport_days": len(days_df),
        "http_calls_made": http_calls_made,
        "synoptic_metars_stored": len(existing_records),
        "output_parquet": str(out_parquet),
        "checkpoint_file": str(ckpt_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Slow-caller synoptic METAR harvester for weather-impacted flights.")
    parser.add_argument("--periods", nargs="*", default=None, help="Specific YYYYMM periods (defaults to all full twin periods).")
    parser.add_argument("--all-airports", action="store_true", help="Include non-ECAC airports (default is ECAC-only).")
    parser.add_argument("--execute", action="store_true", help="Actually fetch missing METARs (default is plan-only).")
    parser.add_argument("--delay", type=float, default=2.5, help="Polite delay in seconds between HTTP API calls (default: 2.5).")
    parser.add_argument("--checkpoint-every", type=int, default=1, help="Write checkpoint every N successful calls (default: 1).")
    parser.add_argument("--max-calls", type=int, default=None, help="Optional cap on HTTP calls for this run.")
    args = parser.parse_args(argv)

    plan = build_master_weather_lists(periods=args.periods, ecac_only=not args.all_airports)

    print("\n=== Synoptic METAR Harvest Plan (00:00 / 06:00 / 12:00 / 18:00 UTC) ===")
    print(f"Periods scanned:                {len(plan['periods_scanned'])} ({plan['periods_scanned'][0]} .. {plan['periods_scanned'][-1]})")
    print(f"Weather-impacted flights:       {plan['total_weather_flights']:,}")
    print(f"Unique ICAO airports:           {plan['unique_airports']:,}")
    print(f"Unique (ICAO, date) pairs:      {plan['unique_airport_days']:,}")
    print(f"Target 4x synoptic METARs:      {plan['synoptic_metars_total']:,}")
    print(f"Already cached/checkpointed:    {plan['already_cached_or_checkpointed_days']:,} airport-days")
    print(f"Remaining API calls needed:     {plan['api_calls_needed']:,} HTTP calls (at {args.delay:.1f}s/call ~ {plan['api_calls_needed']*args.delay/60:.1f} min)")
    print(f"Master lists saved to:          {plan['airports_file']} & {plan['days_file']}\n")

    if not args.execute:
        print("Plan-only mode complete. Pass --execute to begin slow harvesting with checkpoint/resume.")
        return 0

    summary = run_harvest(
        plan=plan,
        delay_sec=args.delay,
        checkpoint_every=args.checkpoint_every,
        max_calls=args.max_calls,
    )
    print("\n=== Harvest Complete / Checkpointed ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
