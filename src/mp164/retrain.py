import json

import mlflow
import pandas as pd
from sklearn.metrics import mean_absolute_error

from mp164.cleaning import load_clean_train, load_later
from mp164.config import data_sha256, load_params, resolve
from mp164.features import build_pipeline, split_xy
from mp164.findings import load_findings, update_findings
from mp164.monitoring import load_version
from mp164.registry import best_v1_run, set_champion
from mp164.train import log_pipeline, setup_mlflow


def split_later(later, params):
    ordered = later.sort_values([params["columns"]["date"], params["columns"]["id"]]).reset_index(drop=True)
    cut = int(len(ordered) * params["monitoring"]["later_fit_fraction"])
    return ordered.iloc[:cut], ordered.iloc[cut:]


def best_spec(params):
    name = best_v1_run(params)["tags.model_name"]
    return next(spec for spec in params["models"] if spec["name"] == name)


def decide(mae_v1, mae_v2, params):
    threshold = 1 - params["monitoring"]["promotion_min_improvement"]
    return "promote" if mae_v2 <= mae_v1 * threshold else "keep"


def main():
    params = load_params()
    setup_mlflow(params)
    train, _ = load_clean_train(params)
    fit_part, check_part = split_later(load_later(params), params)
    spec = best_spec(params)
    combined = pd.concat([train, fit_part], ignore_index=True)
    x, y = split_xy(combined, params)
    x_check, y_check = split_xy(check_part, params)

    v1 = load_version(params, 1)
    mae_v1 = float(mean_absolute_error(y_check, v1.predict(x_check)))

    with mlflow.start_run(run_name=f"v2-{spec['name']}") as run:
        mlflow.set_tags({"stage": "v2", "model_name": spec["name"]})
        mlflow.log_params(
            {
                "model_type": spec["type"],
                "data_sha256": data_sha256(resolve(params["data"]["train"])),
                "train_rows": len(combined),
                "later_fit_rows": len(fit_part),
            }
        )
        mlflow.log_params(spec["params"])
        pipeline = build_pipeline(spec["type"], spec["params"], params).fit(x, y)
        mae_v2 = float(mean_absolute_error(y_check, pipeline.predict(x_check)))
        mlflow.log_metrics({"mae_check": mae_v2, "mae_check_v1": mae_v1})
        log_pipeline(pipeline)
        run_id = run.info.run_id

    name = params["mlflow"]["registered_model_name"]
    version = int(mlflow.register_model(f"runs:/{run_id}/model", name).version)
    decision = decide(mae_v1, mae_v2, params)
    champion = version if decision == "promote" else load_findings(params)["tracking"]["champion_version"]
    set_champion(params, champion)

    update_findings(
        "monitoring",
        {"mae_v1_on_check": round(mae_v1, 2), "mae_v2_on_check": round(mae_v2, 2), "decision": decision},
        params,
    )
    update_findings("tracking", {"champion_version": int(champion)}, params)
    print(
        json.dumps(
            {"mae_v1": mae_v1, "mae_v2": mae_v2, "v2_version": version, "decision": decision, "champion": champion},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
