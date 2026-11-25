import json

import numpy as np
import pandas as pd

from mp164.config import load_params, resolve
from mp164.findings import update_findings


def normalise_text(value):
    return str(value).strip().lower().rstrip(".")


def match_level(value, levels):
    text = normalise_text(value)
    for level in levels:
        if text == level or (text and level.startswith(text)):
            return level
    return text


def check_leaking_column(train, holdout, params):
    target = params["columns"]["target"]
    extra = [c for c in train.columns if c not in holdout.columns and c != target]
    if not extra:
        return {"present": False, "column": None}
    corr = {c: abs(train[c].corr(train[target])) for c in extra if pd.api.types.is_numeric_dtype(train[c])}
    column = max(corr, key=corr.get) if corr else extra[0]
    return {"present": True, "column": column}


def check_unit_mixup(train, params):
    group = params["columns"]["group"]
    factors = params["checks"]["unit_factors"]
    tolerance = params["checks"]["unit_tolerance"]
    sentinels = params["checks"]["sentinel_candidates"]
    best = None
    for column in params["columns"]["numeric"]:
        values = train[[group, column]][~train[column].isin(sentinels)]
        medians = values.groupby(group)[column].median()
        for group_value, median in medians.items():
            others = medians.drop(group_value).median()
            if others <= 0 or median <= 0:
                continue
            ratio = max(median / others, others / median)
            factor = min(factors, key=lambda f: abs(ratio - f) / f)
            if abs(ratio - factor) / factor <= tolerance and (best is None or ratio > best[3]):
                best = (column, group_value, factor, ratio)
    if best is None:
        return {"present": False, "column": None, "group_value": None, "factor": None}
    return {"present": True, "column": best[0], "group_value": best[1], "factor": int(best[2])}


def check_sentinel_value(train, params):
    candidates = params["checks"]["sentinel_candidates"]
    best = None
    for column in params["columns"]["numeric"]:
        counts = train[column].value_counts()
        for value in candidates:
            count = int(counts.get(value, 0))
            if count > 1 and (best is None or count > best[2]):
                best = (column, value, count)
    if best is None:
        return {"present": False, "column": None, "value": None, "count": None}
    return {"present": True, "column": best[0], "value": best[1], "count": best[2]}


def check_duplicate_rows(train, params):
    full = int(train.duplicated().sum())
    without_id = int(train.drop(columns=[params["columns"]["id"]]).duplicated().sum())
    count = max(full, without_id)
    return {"present": count > 0, "count": count if count > 0 else None}


def longest_run(series, dates):
    blocks = (series != series.shift()).cumsum()
    runs = pd.DataFrame({"value": series, "date": dates, "block": blocks}).groupby("block").agg(
        value=("value", "first"), length=("value", "size"), start=("date", "first"), end=("date", "last")
    )
    return runs.sort_values("length").iloc[-1]


def check_stuck_sensor(train, params):
    date = params["columns"]["date"]
    ordered = train.sort_values([date, params["columns"]["id"]]).reset_index(drop=True)
    best = None
    for column in params["columns"]["numeric"]:
        run = longest_run(ordered[column], ordered[date])
        if run["length"] >= params["checks"]["stuck_min_run"] and (best is None or run["length"] > best[1]["length"]):
            best = (column, run)
    if best is None:
        return {"present": False, "column": None, "start_date": None, "end_date": None}
    column, run = best
    return {"present": True, "column": column, "start_date": str(run["start"]), "end_date": str(run["end"])}


def check_target_typos(train, params):
    target = np.sort(train[params["columns"]["target"]].to_numpy())
    factor = params["checks"]["typo_factor"]
    median = np.median(target)
    high = target[target > median * factor / 2]
    rest = target[target <= median * factor / 2]
    if len(high) == 0 or len(rest) == 0 or high.min() / rest.max() < 2:
        return {"present": False, "count": None}
    return {"present": True, "count": int(len(high))}


def check_spelling_variants(train, later, params):
    best = None
    for column in params["columns"]["categorical"]:
        levels = sorted(later[column].dropna().unique())
        raw = train[column].dropna().unique()
        extra = [v for v in raw if v not in levels]
        if extra and (best is None or len(extra) > best[2]):
            best = (column, len(levels), len(extra))
    if best is None:
        return {"present": False, "column": None, "true_levels": None}
    return {"present": True, "column": best[0], "true_levels": best[1]}


def run_checks(train, later, holdout, params):
    return {
        "leaking_column": check_leaking_column(train, holdout, params),
        "unit_mixup": check_unit_mixup(train, params),
        "sentinel_value": check_sentinel_value(train, params),
        "duplicate_rows": check_duplicate_rows(train, params),
        "stuck_sensor": check_stuck_sensor(train, params),
        "target_typos": check_target_typos(train, params),
        "spelling_variants": check_spelling_variants(train, later, params),
    }


def main():
    params = load_params()
    train = pd.read_csv(resolve(params["data"]["train"]))
    later = pd.read_csv(resolve(params["data"]["later"]))
    holdout = pd.read_csv(resolve(params["data"]["holdout"]))
    results = run_checks(train, later, holdout, params)
    update_findings("data_issues", results, params)
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
