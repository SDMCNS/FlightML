"""
Mathematical, Spatial & Edge-Case Stress Tests for the TOC/TOD Vertical Profile Optimiser.

Verifies ECAC-to-ECAC scoping, fuel/CO2/cost conservation laws, weather-exclusion
monotonicity, FIR band-sum invariants, VSD coordinate/distance monotonicity,
multi-month FIR evolution, and error handling.
"""

from __future__ import annotations

import math
import pytest
from starlette.testclient import TestClient

from flightml.api.app import app
from flightml.geo.fra_boundary_engine import is_ecac_airport, is_ecac_fir

client = TestClient(app)


def test_ecac_strict_scoping_across_city_pairs_and_firs():
    """All returned city pairs and FIRs must strictly belong to ECAC."""
    cp_res = client.get("/api/v1/vertical-optimiser/city-pairs?period=202509&limit=200").json()
    assert cp_res["count"] > 50
    for cp in cp_res["city_pairs"]:
        assert is_ecac_airport(cp["adep"]), f"Non-ECAC ADEP {cp['adep']}"
        assert is_ecac_airport(cp["ades"]), f"Non-ECAC ADES {cp['ades']}"

    fir_res = client.get("/api/v1/vertical-optimiser/firs?period=202509&limit=100").json()
    assert fir_res["count"] > 20
    for f in fir_res["firs"]:
        assert is_ecac_fir(f["fir_id"]), f"Non-ECAC FIR {f['fir_id']}"


def test_city_pair_conservation_and_weather_exclusion_monotonicity():
    """Verify CO2/fuel ratios and that excluding weather hours reduces or equals totals."""
    all_res = client.get("/api/v1/vertical-optimiser/city-pairs?period=202509&exclude_weather_hours=false&limit=100").json()
    nowx_res = client.get("/api/v1/vertical-optimiser/city-pairs?period=202509&exclude_weather_hours=true&limit=100").json()

    assert nowx_res["summary"]["total_flights"] <= all_res["summary"]["total_flights"]
    assert nowx_res["summary"]["total_fuel_saved_tonnes"] <= all_res["summary"]["total_fuel_saved_tonnes"]
    assert nowx_res["summary"]["total_co2_saved_tonnes"] <= all_res["summary"]["total_co2_saved_tonnes"]
    assert nowx_res["summary"]["total_fuel_cost_saved_eur"] <= all_res["summary"]["total_fuel_cost_saved_eur"]

    for cp in all_res["city_pairs"]:
        assert 45.0 <= cp["cdo_score_pct"] <= 99.5
        assert 50.0 <= cp["cco_score_pct"] <= 99.5
        assert cp["co2_saved_tonnes"] == pytest.approx(cp["fuel_saved_tonnes"] * 3.16, abs=1.5)
        assert math.isfinite(cp["fuel_cost_saved_eur"]) and cp["fuel_cost_saved_eur"] >= 0.0


def test_fir_band_sum_and_index_bounds():
    """Sampled FL bands must sum exactly to climb + descent level-offs, and index must be in [0, 100]."""
    firs = client.get("/api/v1/vertical-optimiser/firs?period=202509&limit=100").json()["firs"]
    for f in firs:
        assert 0.0 <= f["interruption_index"] <= 100.0
        assert 0.0 <= f["cruise_cap_rate_pct"] <= 100.0
        band_sum = f["band_fl50_120"] + f["band_fl120_180"] + f["band_fl180_245"]
        lo_sum = f["climb_level_offs_sample"] + f["descent_level_offs_sample"]
        assert band_sum == lo_sum


def test_vsd_monotonicity_and_european_geo_bounds():
    """VSD cumulative distance must be monotonic and coordinates must lie within ECAC bounds."""
    fl_res = client.get("/api/v1/vertical-optimiser/city-pairs/EGLL/EHAM/flights?period=202509&limit=5").json()
    assert fl_res["count"] >= 1
    for fl in fl_res["flights"]:
        assert fl["fuel_saved_kg"] == pytest.approx(fl["actual_fuel_kg"] - fl["ideal_fuel_kg"], abs=1.0)
        assert fl["co2_saved_kg"] == pytest.approx(fl["fuel_saved_kg"] * 3.16, abs=5.0)

    fid = fl_res["flights"][0]["ectrl_id"]
    vsd = client.get(f"/api/v1/vertical-optimiser/flights/{fid}/vsd?period=202509").json()
    for curve_name in ("planned", "actual", "ideal"):
        pts = vsd["curves"][curve_name]
        assert len(pts) >= 3
        dists = [p["distance_nm"] for p in pts]
        assert dists == sorted(dists)
        for p in pts:
            assert 20.0 <= p["latitude"] <= 75.0
            assert -35.0 <= p["longitude"] <= 55.0


def test_multi_month_fir_evolution_and_errors():
    """Verify multi-month FIR evolution consistency and clean 404s on missing resources."""
    for fir_id in ("LFFFUIR", "EGTTUIR", "EDUUUIR"):
        evo = client.get(f"/api/v1/vertical-optimiser/firs/{fir_id}/evolution")
        assert evo.status_code == 200
        d = evo.json()
        assert d["months_count"] >= 6
        periods = [s["period"] for s in d["series"]]
        assert periods == sorted(periods)

    assert client.get("/api/v1/vertical-optimiser/city-pairs?period=199901").status_code == 404
    assert client.get("/api/v1/vertical-optimiser/flights/999999999/vsd?period=202509").status_code == 404
    assert client.get("/api/v1/vertical-optimiser/firs/NO_SUCH_FIR/evolution").status_code == 404
