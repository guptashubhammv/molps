import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import PARAMS, app
from mp164.features import build_pipeline, split_xy

VALID = {
    "flats_occupied": 180,
    "temp_c": 35.0,
    "garden_area_m2": 900,
    "tank_level_morning_pct": 60,
    "leak_complaints": 5,
    "supply_hours": 6.5,
    "supply_source": "municipal",
    "tower": "Tower A",
}


@pytest.fixture
def client():
    frame = pd.DataFrame([dict(VALID, litres_per_day=30000), dict(VALID, flats_occupied=250, tower="Tower B", supply_source="tanker", litres_per_day=40000), dict(VALID, flats_occupied=90, tower="Tower C", supply_source="borewell", litres_per_day=20000)])
    x, y = split_xy(frame, PARAMS)
    app.state.model = build_pipeline("ridge", {"alpha": 1.0}, PARAMS).fit(x, y)
    yield TestClient(app)
    app.state.model = None


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_valid(client):
    response = client.post("/predict", json=VALID)
    assert response.status_code == 200
    assert isinstance(response.json()["prediction"], float)


def test_predict_normalises_spelling(client):
    response = client.post("/predict", json=dict(VALID, supply_source=" MUN."))
    assert response.status_code == 200


def test_temp_above_70_rejected(client):
    assert client.post("/predict", json=dict(VALID, temp_c=70.5)).status_code == 422


def test_negative_supply_hours_rejected(client):
    assert client.post("/predict", json=dict(VALID, supply_hours=-0.1)).status_code == 422


def test_missing_field_rejected(client):
    body = dict(VALID)
    body.pop("tower")
    assert client.post("/predict", json=body).status_code == 422
