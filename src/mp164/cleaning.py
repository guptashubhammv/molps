import numpy as np
import pandas as pd

from mp164.config import load_params, resolve
from mp164.data_checks import match_level


def clean_features(df, params, levels):
    df = df.copy()
    column = params["cleaning"]["spelling"]["column"]
    if column in df.columns:
        df[column] = df[column].map(lambda v: match_level(v, levels))
    return df


def clean_train(df, params, levels):
    rules = params["cleaning"]
    columns = params["columns"]
    df = clean_features(df, params, levels)
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset=[c for c in df.columns if c != columns["id"]])

    sentinel = rules.get("sentinel")
    if sentinel:
        df[sentinel["column"]] = df[sentinel["column"]].astype(float).replace(sentinel["value"], np.nan)

    unit = rules.get("unit_mixup")
    if unit:
        mask = df[columns["group"]] == unit["group_value"]
        df[unit["column"]] = df[unit["column"]].astype(float)
        df.loc[mask, unit["column"]] = df.loc[mask, unit["column"]] / unit["factor"]

    stuck = rules.get("stuck_sensor")
    if stuck:
        dates = df[columns["date"]]
        mask = (dates >= stuck["start_date"]) & (dates <= stuck["end_date"])
        df[stuck["column"]] = df[stuck["column"]].astype(float)
        df.loc[mask, stuck["column"]] = np.nan

    if rules.get("target_typos"):
        target = columns["target"]
        limit = df[target].median() * params["checks"]["typo_factor"] / 2
        df.loc[df[target] > limit, target] = df.loc[df[target] > limit, target] / params["checks"]["typo_factor"]

    if rules.get("leaking_column"):
        df = df.drop(columns=[rules["leaking_column"]])

    return df.reset_index(drop=True)


def category_levels(params):
    later = pd.read_csv(resolve(params["data"]["later"]))
    return sorted(later[params["cleaning"]["spelling"]["column"]].unique())


def load_clean_train(params=None):
    params = params or load_params()
    levels = category_levels(params)
    raw = pd.read_csv(resolve(params["data"]["train"]))
    return clean_train(raw, params, levels), levels


def load_later(params=None):
    params = params or load_params()
    levels = category_levels(params)
    later = pd.read_csv(resolve(params["data"]["later"]))
    return clean_features(later, params, levels)


if __name__ == "__main__":
    cleaned, _ = load_clean_train()
    print(cleaned.describe(include="all").T)
