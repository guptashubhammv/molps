import numpy as np
import pandas as pd

from mp164.cleaning import clean_train
from mp164.config import load_params
from mp164.data_checks import check_sentinel_value, check_stuck_sensor, match_level
from mp164.features import build_pipeline, split_xy

LEVELS = ["borewell", "municipal", "tanker"]


def make_frame():
    return pd.DataFrame(
        {
            "record_id": ["R1", "R2", "R3", "R4", "R5"],
            "date": ["2026-04-25", "2026-04-26", "2026-05-01", "2026-05-12", "2026-05-13"],
            "flats_occupied": [100, -1, 120, 130, 140],
            "temp_c": [30.0, 31.0, 32.0, 33.0, 34.0],
            "garden_area_m2": [500, 600, 700, 800, 900],
            "tank_level_morning_pct": [50, 76, 76, 76, 60],
            "leak_complaints": [1, 2, 3, 4, 5],
            "supply_hours": [6.0, 360.0, 7.0, 8.0, 9.0],
            "supply_source": [" Municipal", "bor.", "TANKER", "municipal", "tan."],
            "tower": ["Tower A", "Tower C", "Tower B", "Tower A", "Tower B"],
            "litres_per_day": [20000, 21000, 22000, 23000, 24000],
        }
    )


def test_spelling_variants_collapse():
    assert [match_level(v, LEVELS) for v in [" Municipal", "bor.", "TANKER", "tan.", "mun."]] == [
        "municipal",
        "borewell",
        "tanker",
        "tanker",
        "municipal",
    ]


def test_clean_train_fixes_known_problems():
    params = load_params()
    frame = make_frame()
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    cleaned = clean_train(duplicated, params, LEVELS)
    assert len(cleaned) == 5
    assert set(cleaned["supply_source"]) <= set(LEVELS)
    assert np.isnan(cleaned.loc[1, "flats_occupied"])
    assert cleaned.loc[1, "supply_hours"] == 6.0
    assert cleaned["tank_level_morning_pct"].isna().sum() == 3


def test_checks_find_sentinel_and_stuck_sensor():
    params = dict(load_params())
    params["checks"] = dict(params["checks"], stuck_min_run=3)
    frame = make_frame()
    assert check_sentinel_value(pd.concat([frame, frame]), params)["value"] == -1
    stuck = check_stuck_sensor(frame, params)
    assert stuck["column"] == "tank_level_morning_pct"
    assert stuck["start_date"] == "2026-04-26"
    assert stuck["end_date"] == "2026-05-12"


def test_pipeline_fits_and_predicts():
    params = load_params()
    cleaned = clean_train(make_frame(), params, LEVELS)
    x, y = split_xy(cleaned, params)
    pipeline = build_pipeline("ridge", {"alpha": 1.0}, params)
    pipeline.fit(x, y)
    assert len(pipeline.predict(x)) == len(x)
