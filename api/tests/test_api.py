"""
Tests for the PCET Rate Engine FastAPI endpoints.
"""

import pytest
from fastapi.testclient import TestClient

from pcet_engine.api.app import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["version"] == "0.1.0"


def test_rate_parameters_slo1():
    """SLO-1 benchmark: KIE should be approximately 73 (large tunneling)."""
    payload = {
        "V_el": 0.6,
        "delta_G": -5.4,
        "lambda_reorg": 19.0,
        "omega_H": 2900.0,
        "d_DA": 2.69,
        "method": "vibronic_multi",
        "temperature": 298.15,
        "delta_0": 0.50,
    }
    resp = client.post("/v1/rate/parameters", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["k_H"] > 0
    assert data["k_D"] > 0
    # SLO-1 KIE is experimentally 81; our model with delta_0=0.50 gives ~73
    assert 30 < data["KIE"] < 200, f"KIE={data['KIE']} out of expected range"
    assert data["method"] == "vibronic_multi"
    assert "X-Process-Time" in resp.headers


def test_rate_bad_method():
    """Invalid method should return 422."""
    payload = {
        "V_el": 0.6,
        "delta_G": -5.4,
        "lambda_reorg": 19.0,
        "omega_H": 2900.0,
        "d_DA": 2.69,
        "method": "bogus_method",
    }
    resp = client.post("/v1/rate/parameters", json=payload)
    assert resp.status_code == 422


def test_benchmarks():
    """Should return all benchmark enzyme systems."""
    resp = client.get("/v1/benchmarks")
    assert resp.status_code == 200
    data = resp.json()
    # 26 systems. "bc1" and "MR" were retracted 2026-07 for unverifiable
    # experimental data — do not re-add them to this expected set.
    assert len(data) == 26
    names = {s["name"] for s in data}
    assert {"SLO-1", "AADH", "MADH", "PHM", "RNR"}.issubset(names)
    assert {"SLO-1-L546A", "SLO-1-L754A", "SLO-1-DM"}.issubset(names)
    assert {"GO", "LADH", "CAO", "DHFR", "TSase", "MAO"}.issubset(names)
    assert not {"bc1", "MR"} & names
    for sys in data:
        assert sys["KIE_pred"] > 0
        assert sys["k_H_pred"] > 0


def test_electrochemical():
    """Electrochemical endpoint should return positive k_H."""
    payload = {
        "V_el": 0.6,
        "delta_G_base": -5.0,
        "lambda_reorg": 20.0,
        "omega_H": 3000.0,
        "d_DA": 2.7,
        "overpotential": 0.1,
        "direction": "anodic",
        "temperature": 298.15,
    }
    resp = client.post("/v1/rate/electrochemical", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["k_H"] > 0
    assert data["direction"] == "anodic"


def test_uncertainty():
    """UQ endpoint: KIE_mean > 0 and sensitivities should be present."""
    payload = {
        "V_el": 0.6,
        "V_el_err": 0.1,
        "delta_G": -5.4,
        "delta_G_err": 1.0,
        "lambda_reorg": 19.0,
        "lambda_reorg_err": 2.0,
        "omega_H": 2900.0,
        "omega_H_err": 100.0,
        "d_DA": 2.69,
        "d_DA_err": 0.05,
        "n_samples": 50,
        "seed": 42,
        "temperature": 298.15,
    }
    resp = client.post("/v1/rate/uncertainty", json=payload)
    assert resp.status_code == 200
    data = resp.json()
    assert data["KIE_mean"] > 0
    assert data["k_H_mean"] > 0
    assert len(data["sensitivities"]) > 0
    assert data["n_samples"] > 0
