"""End-to-end integration tests for AngleDrop + Drop-3D science stack."""
from __future__ import annotations

import io
import math
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
APP_DIR = HERE.parent
ROOT = APP_DIR.parent
for _p in (str(APP_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import server as S  # noqa: E402  adds step dirs to sys.path and loads extensions
import drop3d  # noqa: E402
import pipeline as P  # noqa: E402
import preprocess as pp  # noqa: E402
from extensions import drop3d_models as dm  # noqa: E402


@pytest.fixture(scope="module")
def client():
    S.app.config["TESTING"] = True
    with S.app.test_client() as c:
        yield c


def test_legacy_and_science_pages_healthy(client):
    for route in ("/", "/classic", "/science", "/api/ping", "/api/meta", "/api/extensions"):
        resp = client.get(route)
        assert resp.status_code == 200, f"{route} returned {resp.status_code}"
    ping = client.get("/api/ping").get_json()
    assert ping["ok"] is True


def test_science_info_and_fsrcnn_paths(client):
    resp = client.get("/api/science/info")
    assert resp.status_code == 200
    info = resp.get_json()
    assert info["ok"] is True
    assert info["drop3d_version"] == drop3d.__version__
    assert len(info["modules"]) == 12
    assert "water" in info["probe_liquids"]
    assert "water" in info["density_presets"]
    assert set(info["dynamics_scenarios"]) == set(drop3d.SCENARIOS)
    for model_name in ("FSRCNN_x3.pb", "FSRCNN_x4.pb", "FSRCNN-small_x4.pb"):
        assert model_name in info["fsrcnn_models"]
    assert Path(pp._model_path(3)).name == "FSRCNN_x3.pb"
    assert Path(pp._model_path(4)).name == "FSRCNN_x4.pb"
    assert Path(pp._model_path(3)).is_file()
    assert Path(pp._model_path(4)).is_file()


def test_pendant_sample(client):
    resp = client.post("/api/science/pendant/sample", json={})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data["image"].startswith("data:image/png;base64,")
    assert data["is_synthetic"] is True
    truth = data["truth"]
    assert truth["bond"] > 0
    assert truth["radius_px"] > 0
    assert isinstance(truth["apex"], list) and len(truth["apex"]) == 2


def test_pendant_valid_and_low_bond_refusal(client):
    good = client.post(
        "/api/science/pendant",
        json={
            "synthetic": True,
            "bond": 0.30,
            "radius_px": 60.0,
            "delta_rho": 998.2,
            "px_size_mm": 0.025,
            "u_px_size_frac": 0.01,
            "u_delta_rho": 0.5,
            "u_radius_px": 0.5,
            "u_bond": 0.01,
        },
    )
    assert good.status_code == 200
    g = good.get_json()
    assert g["ok"] is True
    assert g["gamma_mN_m"] == pytest.approx(73.5, abs=3.0)
    assert g["uncertainty"] is not None
    assert "reported_interval" in g["uncertainty"]
    assert g["preview"].startswith("data:image/png;base64,")

    low = client.post(
        "/api/science/pendant",
        json={
            "synthetic": True,
            "bond": 0.02,
            "radius_px": 60.0,
            "delta_rho": 998.2,
            "px_size_mm": 0.025,
        },
    )
    assert low.status_code == 200
    l = low.get_json()
    assert l["ok"] is False
    assert l["gamma_mN_m"] is None
    assert l["uncertainty"] is None
    assert "REJECT_ILL_CONDITIONED" in l["error_codes"]


def test_pendant_multipart_needle_and_validation(client):
    synth = drop3d.synthesise_drop_image(bond=0.30, radius_px=60.0, shape=(320, 240), noise=2.0, seed=0)
    img_u8 = np.clip(synth["image"], 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", img_u8)
    assert ok
    resp = client.post(
        "/api/science/pendant",
        data={
            "file": (io.BytesIO(buf.tobytes()), "pendant.png"),
            "delta_rho": "998.2",
            "needle_diameter_mm": "1.5",
            "needle_px": "60",
        },
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data["calibration"]["px_size_mm"] == pytest.approx(0.025, abs=1e-6)

    missing_cal = client.post(
        "/api/science/pendant",
        json={"synthetic": True, "delta_rho": 998.2},
    )
    assert missing_cal.status_code == 400

    bad_img = client.post(
        "/api/science/pendant",
        data={"file": (io.BytesIO(b"not-an-image"), "bad.png"), "delta_rho": "998.2", "px_size_mm": "0.025"},
        content_type="multipart/form-data",
    )
    assert bad_img.status_code == 400


def test_sfe_endpoint(client):
    resp = client.post(
        "/api/science/sfe",
        json={"liquids": ["water", "diiodomethane", "ethylene_glycol"], "angles": [75, 45, 52]},
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    for key in ("OWRK", "Wu", "Fowkes", "van Oss-Good", "Zisman"):
        assert key in data["models"]
    assert data["spread"]["range"] > 0
    assert data["recommended"]

    assert client.post("/api/science/sfe", json={"liquids": ["water"], "angles": [75]}).status_code == 400
    assert client.post("/api/science/sfe", json={"liquids": ["water", "diiodomethane"], "angles": [75]}).status_code == 400


def test_contact_qc_endpoint(client):
    good = client.post("/api/science/contact-qc", json={"synthetic": True, "contact_angle_deg": 115.0})
    assert good.status_code == 200
    g = good.get_json()
    assert g["ok"] is True
    gs = g["workflow"]["samples"][0]
    assert gs["published"] is True
    assert gs["theta_deg"] == pytest.approx(115.0, abs=0.5)

    # Asymmetric contour: left 115 deg, right 60 deg
    a_l = np.linspace(0.0, math.radians(115.0), 40)
    a_r = np.linspace(0.0, math.radians(60.0), 40)
    R = 100.0
    left = np.column_stack([200.0 - R * np.sin(a_l), 300.0 - R * (np.cos(a_l) - math.cos(math.radians(115.0)))])
    right = np.column_stack([200.0 + R * np.sin(a_r), 300.0 - R * (np.cos(a_r) - math.cos(math.radians(60.0)))])
    pts = np.vstack([left[::-1], right[1:]])
    bad = client.post(
        "/api/science/contact-qc",
        json={"points": pts.tolist(), "baseline_y": 300.0, "axis_x": 200.0, "frame": "image_px"},
    )
    assert bad.status_code == 200
    b = bad.get_json()
    bs = b["workflow"]["samples"][0]
    assert bs["published"] is False


def test_uncertainty_respects_k_and_draws(client):
    resp = client.post(
        "/api/science/uncertainty",
        json={
            "delta_rho": 998.2,
            "radius_px": 130.0,
            "px_size_mm": 0.00714,
            "bond": 0.35,
            "k": 3.0,
            "u_px_size_frac": 0.01,
            "u_radius_frac": 0.005,
            "u_bond_frac": 0.01,
            "monte_carlo": True,
            "n_samples": 1000,
        },
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data["gum"]["k"] == pytest.approx(3.0)
    assert data["monte_carlo"] is not None
    assert "1000" in data["monte_carlo"]["method"]

    no_mc = client.post(
        "/api/science/uncertainty",
        json={
            "delta_rho": 998.2,
            "radius_px": 130.0,
            "px_size_mm": 0.00714,
            "bond": 0.35,
            "monte_carlo": False,
            "n_samples": 1000,
        },
    )
    assert no_mc.status_code == 200
    assert no_mc.get_json()["monte_carlo"] is None


def test_conformal_endpoint(client):
    scores = [0.2 + 0.05 * i for i in range(25)]
    cal = client.post("/api/science/conformal", json={"action": "calibrate", "scores": scores, "alpha": 0.05})
    assert cal.status_code == 200
    assert cal.get_json()["required_n"] >= 19

    pred = client.post(
        "/api/science/conformal",
        json={"action": "predict", "scores": scores, "value": 72.0, "max_half_width": 5.0},
    )
    assert pred.status_code == 200
    assert pred.get_json()["interval"]["lo"] < 72.0 < pred.get_json()["interval"]["hi"]

    refused = client.post("/api/science/conformal", json={"action": "predict", "scores": scores, "value": 72.0})
    assert refused.status_code == 400

    exch = client.post(
        "/api/science/conformal",
        json={"action": "exchangeability", "scores": scores, "new_scores": scores[:10]},
    )
    assert exch.status_code == 200
    assert "exchangeability" in exch.get_json()


def test_oscillation_endpoint(client):
    resp = client.post("/api/science/oscillation", json={"synthetic": True, "frequency_hz": 1.0, "delta_deg": 20.0})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["ok"] is True
    assert data["delta_deg"] == pytest.approx(20.0, abs=1.5)

    missing_f = client.post("/api/science/oscillation", json={"synthetic": True})
    assert missing_f.status_code == 200
    assert missing_f.get_json()["ok"] is False


def test_dynamics_hazards_and_sliding(client):
    ok_hz = client.post(
        "/api/science/dynamics/hazards",
        json={"scenario": "oscillating", "fps": 50, "frequency_hz": 1.0, "frames_per_cycle": 50},
    )
    assert ok_hz.status_code == 200
    h = ok_hz.get_json()
    assert h["ok"] is True
    assert len(h["blocking"]) >= 1
    assert len(h["serious"]) >= 1

    bad_hz = client.post("/api/science/dynamics/hazards", json={"scenario": "pendant"})
    assert bad_hz.status_code == 400
    assert bad_hz.get_json()["ok"] is False

    f = client.post(
        "/api/science/dynamics/sliding",
        json={"kind": "furmidge", "width_m": 0.002, "gamma_mN_m": 72.8, "theta_a_deg": 95, "theta_r_deg": 85},
    )
    assert f.status_code == 200 and f.get_json()["ok"] is True

    hyst = client.post(
        "/api/science/dynamics/sliding",
        json={"kind": "hysteresis", "theta_a_deg": 95, "theta_r_deg": 85},
    )
    assert hyst.status_code == 200 and hyst.get_json()["hysteresis_deg"] == pytest.approx(10.0)

    ca = client.post(
        "/api/science/dynamics/sliding",
        json={"kind": "capillary", "viscosity_Pas": 0.001, "velocity_m_s": 0.01, "gamma_mN_m": 72.8},
    )
    assert ca.status_code == 200 and ca.get_json()["ca"] > 0

    cv = client.post(
        "/api/science/dynamics/sliding",
        json={"kind": "cox_voinov", "theta_s_deg": 70.0, "ca": 1e-4, "ln_b_over_a": 10.0},
    )
    assert cv.status_code == 200 and cv.get_json()["ok"] is True

    unk = client.post("/api/science/dynamics/sliding", json={"kind": "unknown"})
    assert unk.status_code == 400


def test_classic_drop3d_extensions_and_qc_export(client):
    assert "drop3d_circle" in P.METHOD_CATALOG["angle"]
    assert "drop3d_ellipse" in P.METHOD_CATALOG["angle"]

    r_apex = 250.0
    R = 100.0
    for theta in (60.0, 120.0):
        a = np.linspace(0.0, math.radians(theta), 60)
        z = R * (np.cos(a) - math.cos(math.radians(theta)))
        r_left = r_apex - R * np.sin(a)
        r_right = r_apex + R * np.sin(a)
        for side, r_arr in (("left", r_left), ("right", r_right)):
            ctx = {"r_apex": r_apex, "contact_r": float(r_arr[-1])}
            c_res = dm.drop3d_circle(r_arr, z, side, ctx)
            e_res = dm.drop3d_ellipse(r_arr, z, side, ctx)
            assert c_res["angle_deg"] == pytest.approx(theta, abs=0.05)
            assert e_res["angle_deg"] == pytest.approx(theta, abs=0.05)

    img_bytes = (HERE / "sample_drop.png").read_bytes()
    up = client.post(
        "/api/upload",
        data={"files": (io.BytesIO(img_bytes), "sample_drop.png")},
        content_type="multipart/form-data",
    )
    uid = up.get_json()["added"][0]["id"]
    run = client.post("/api/run", json={"id": uid, "angle_method": "drop3d_circle"})
    assert run.status_code == 200 and run.get_json()["ok"] is True
    exp = client.get(f"/api/export/ext/drop3d_qc_json?id={uid}")
    assert exp.status_code == 200
    payload = exp.get_json()
    assert payload["drop3d_version"] == drop3d.__version__
    assert "qc_summary" in payload


def test_studio_lab_image_endpoint(client):
    img_bytes = (HERE / "sample_drop.png").read_bytes()
    resp = client.post(
        "/lab/image",
        data={"file": (io.BytesIO(img_bytes), "sample_drop.png")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 200
    data = resp.get_json()
    assert "row" in data and data["row"]["avg"] > 0
