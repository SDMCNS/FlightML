"""Unit tests for the slow-caller synoptic METAR weather harvester and checkpoint/resume."""

from __future__ import annotations

import json
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from harvest_weather_metars import (  # noqa: E402
    extract_synoptic_metars_for_day,
    run_harvest,
)


class _StubMetarClient:
    """In-memory stub simulating IEM ASOS daily METAR responses without network calls."""

    def __init__(self, fail_on_call: int | None = None) -> None:
        self.calls = 0
        self.fail_on_call = fail_on_call

    def _get_cache_path(self, station: str, start_dt, end_dt) -> Path:
        return Path(f"nonexistent_cache_{station}.parquet")

    def fetch_station_metars(self, station: str, start_dt, end_dt) -> pd.DataFrame:
        self.calls += 1
        if self.fail_on_call is not None and self.calls == self.fail_on_call:
            raise RuntimeError("Simulated API outage")

        dt_str = start_dt.strftime("%Y-%m-%d")
        rows = []
        for hr in (0, 6, 12, 18):
            rows.append(
                {
                    "station_id": station,
                    "timestamp": f"{dt_str} {hr:02d}:20:00",
                    "flight_category": "IFR" if hr == 6 else "VFR",
                    "temp_c": 12.0,
                    "dewpoint_c": 9.0,
                    "wind_dir_deg": 240,
                    "wind_speed_kts": 18.0,
                    "wind_gust_kts": None,
                    "visibility_sm": 3.0 if hr == 6 else 10.0,
                    "ceiling_ft": 800.0 if hr == 6 else None,
                    "raw_metar": f"{station} {dt_str} {hr:02d}20Z 24018KT",
                }
            )
        return pd.DataFrame(rows)


def test_extract_synoptic_metars_for_day():
    stub = _StubMetarClient()
    df_day = stub.fetch_station_metars("EGLL", pd.Timestamp("2025-09-01"), pd.Timestamp("2025-09-02"))
    recs = extract_synoptic_metars_for_day(df_day, "EGLL", "2025-09-01")
    assert len(recs) == 4
    assert [r["synoptic_hour_utc"] for r in recs] == [0, 6, 12, 18]
    assert recs[1]["flight_category"] == "IFR"


def test_harvest_checkpoint_and_resume(tmp_path: Path):
    repo_dir = tmp_path / "weather_repo"
    repo_dir.mkdir()
    pd.DataFrame(
        [
            {"icao": "EGLL", "date": "2025-09-01", "weather_flights": 40},
            {"icao": "EHAM", "date": "2025-09-01", "weather_flights": 35},
            {"icao": "LFPG", "date": "2025-09-02", "weather_flights": 25},
        ]
    ).to_csv(repo_dir / "master_airport_days.csv", index=False)

    # First run fails on call #2 -> should checkpoint item #1 cleanly
    stub_fail = _StubMetarClient(fail_on_call=2)
    try:
        run_harvest(plan={}, repo_dir=repo_dir, delay_sec=0.0, checkpoint_every=1, client=stub_fail)
        assert False, "Expected simulated failure"
    except RuntimeError:
        pass

    ckpt = json.loads((repo_dir / "checkpoint.json").read_text(encoding="utf-8"))
    assert ckpt["last_completed"] == "EGLL_2025-09-01"
    assert ckpt["completed"] == ["EGLL_2025-09-01"]

    # Second run resumes and only makes 2 more calls (EHAM + LFPG), totaling 12 synoptic METARs
    stub_ok = _StubMetarClient()
    summary = run_harvest(plan={}, repo_dir=repo_dir, delay_sec=0.0, checkpoint_every=1, client=stub_ok)
    assert stub_ok.calls == 2
    assert summary["last_completed"] == "LFPG_2025-09-02"
    assert summary["completed_airport_days"] == 3
    assert summary["synoptic_metars_stored"] == 12
