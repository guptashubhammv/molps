import json

import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.metrics import mean_absolute_error

from mp164.cleaning import load_clean_train, load_later
from mp164.config import load_params
from mp164.features import split_xy
from mp164.findings import update_findings


def psi(expected, actual, bins=10, eps=1e-6):
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    expected_pct = np.histogram(expected, edges)[0] / len(expected)
    actual_pct = np.histogram(actual, edges)[0] / len(actual)
    expected_pct = np.clip(expected_pct, eps, None)
    actual_pct = np.clip(actual_pct, eps, None)
    return float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))


def psi_table(train, later, params):
    bins = params["monitoring"]["psi_bins"]
    return {c: round(psi(train[c], later[c], bins), 4) for c in params["columns"]["numeric"]}


def load_version(params, version):
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    return mlflow.sklearn.load_model(f"models:/{params['mlflow']['registered_model_name']}/{version}")


def mae_by_group(model, df, params):
    group = params["columns"]["group"]
    result = {}
    for value, part in df.groupby(group):
        x, y = split_xy(part, params)
        result[value] = round(float(mean_absolute_error(y, model.predict(x))), 2)
    return result


def main():
    params = load_params()
    train, _ = load_clean_train(params)
    later = load_later(params)
    scores = psi_table(train, later, params)
    v1 = load_version(params, 1)
    groups = mae_by_group(v1, later, params)
    report = {
        "psi": scores,
        "most_drifted_feature": max(scores, key=scores.get),
        "mae_by_group": groups,
        "worst_served_group": max(groups, key=groups.get),
    }
    update_findings("monitoring", report, params)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
