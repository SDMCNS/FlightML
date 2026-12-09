"""Unit and mathematical invariant tests for the TOC/TOD & Vertical Profile Optimiser router."""

from __future__ import annotations

import pytest
from starlette.testclient import TestClient

from flightml.api.app import app
from flightml.geo.fra_boundary_engine import is_ecac_airport, is_ecac_fir

client = TestClient(app)


def test_existing_apis_untouched():
    assert client.get("/").status_code == 200
    assert client.get("/api/v1/fra-dashboard/overview").status_code == 200


def test_vertical_periods_and_city_pairs():
    res_p = client.get("/api/v1/vertical-optimiser/periods")
    assert res_p.status_code == 200
    periods = res_p.json()["periods"]
    assert "202509" in periods

    res_all = client.get("/api/v1/vertical-optimiser/city-pairs?period=202509&limit=20")
    assert res_all.status_code == 200
    d_all = res_all.json()
    assert d_all["count"] == 20
    assert d_all["summary"]["total_flights"] > 400_000
    assert d_all["summary"]["total_fuel_saved_tonnes"] > 0
    for cp in d_all["city_pairs"]:
        assert is_ecac_airport(cp["adep"]), f"Non-ECAC ADEP {cp['adep']}"
        assert is_ecac_airport(cp["ades"]), f"Non-ECAC ADES {cp['ades']}"

    # Airport filter on city-pairs
    res_egll = client.get("/api/v1/vertical-optimiser/city-pairs?period=202509&airport=EGLL&limit=20").json()
    assert res_egll["count"] > 0
    for cp in res_egll["city_pairs"]:
        assert cp["adep"] == "EGLL" or cp["ades"] == "EGLL"

    # Excluding weather-impacted hours must have <= flights and <= fuel saved
    res_nowx = client.get("/api/v1/vertical-optimiser/city-pairs?period=202509&exclude_weather_hours=true&limit=20")
    assert res_nowx.status_code == 200
    d_nowx = res_nowx.json()
    assert d_nowx["summary"]["total_flights"] <= d_all["summary"]["total_flights"]
    assert d_nowx["summary"]["total_fuel_saved_tonnes"] <= d_all["summary"]["total_fuel_saved_tonnes"]


def test_vertical_firs_and_geometry():
    res_f = client.get("/api/v1/vertical-optimiser/firs?period=202509&limit=30")
    assert res_f.status_code == 200
    f_data = res_f.json()
    assert f_data["count"] > 10
    top = f_data["firs"][0]
    assert 0.0 <= top["interruption_index"] <= 100.0
    assert top["flights_in_fir"] >= 500
    for f in f_data["firs"]:
        assert is_ecac_fir(f["fir_id"]), f"Non-ECAC FIR {f['fir_id']}"

    res_g = client.get("/api/v1/vertical-optimiser/firs/geometry?period=202509")
    assert res_g.status_code == 200
    g_data = res_g.json()
    assert g_data["type"] == "FeatureCollection"
    assert g_data["count"] > 10


def test_city_pair_flights_and_vsd_curves():
    cp_res = client.get("/api/v1/vertical-optimiser/city-pairs?period=202509&limit=1").json()
    cp = cp_res["city_pairs"][0]

    fl_res = client.get(f"/api/v1/vertical-optimiser/city-pairs/{cp['adep']}/{cp['ades']}/flights?period=202509&limit=5")
    assert fl_res.status_code == 200
    flights = fl_res.json()["flights"]
    assert len(flights) >= 1

    # Date filter on flights list
    fl_day = client.get(
        f"/api/v1/vertical-optimiser/city-pairs/{cp['adep']}/{cp['ades']}/flights?period=202509&date=2025-09-15&limit=10"
    )
    assert fl_day.status_code == 200
    for f in fl_day.json()["flights"]:
        assert f["actual_off_block_time"].startswith("2025-09-15")

    fl0 = flights[0]
    assert fl0["fuel_saved_kg"] == pytest.approx(fl0["actual_fuel_kg"] - fl0["ideal_fuel_kg"], abs=1.0)

    vsd_res = client.get(f"/api/v1/vertical-optimiser/flights/{fl0['ectrl_id']}/vsd?period=202509")
    assert vsd_res.status_code == 200
    vsd = vsd_res.json()
    assert len(vsd["curves"]["actual"]) >= 5
    assert len(vsd["curves"]["ideal"]) >= 5
    assert vsd["curves"]["actual"][0]["distance_nm"] == 0.0
    # Cumulative distance must be monotonically non-decreasing
    dists = [pt["distance_nm"] for pt in vsd["curves"]["actual"]]
    assert dists == sorted(dists)


def test_vertical_optimiser_spa_mount():
    res = client.get("/toc-tod-optimiser/")
    assert res.status_code == 200
    assert "TOC/TOD & Vertical Profile" in res.text


def test_vertical_fir_evolution_endpoint():
    res = client.get("/api/v1/vertical-optimiser/firs/LFFFUIR/evolution")
    assert res.status_code == 200
    data = res.json()
    assert data["fir_id"] == "LFFFUIR"
    assert data["months_count"] >= 1
    assert "interruption_index" in data["series"][0]


def test_flight_weather_attribution_endpoint():
    fl_res = client.get("/api/v1/vertical-optimiser/city-pairs/EDDF/EDDM/flights?period=202509&limit=10")
    assert fl_res.status_code == 200
    flights = fl_res.json()["flights"]
    assert len(flights) >= 1
    statuses = {f["weather_status"] for f in flights}
    assert statuses.issubset({"confirmed_weather", "unconfirmed_delay", "pending_metar", "procedural"})
    # EDDF & EDDM are 100% METAR-verified in 202509, so none should be pending_metar
    assert "pending_metar" not in statuses

    fid = flights[0]["ectrl_id"]
    w_res = client.get(f"/api/v1/vertical-optimiser/flights/{fid}/weather?period=202509")
    assert w_res.status_code == 200
    w = w_res.json()
    assert w["ectrl_id"] == fid
    assert "dep_metar" in w and "arr_metar" in w
    assert "dep_history_6h" in w and "arr_history_6h" in w
    assert "knock_on_weather_detected" in w
