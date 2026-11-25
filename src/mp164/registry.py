from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from mp164.config import load_params, resolve
from mp164.findings import update_findings


def best_v1_run(params):
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    experiment = mlflow.get_experiment_by_name(params["mlflow"]["experiment_name"])
    runs = mlflow.search_runs(
        [experiment.experiment_id], filter_string="tags.stage = 'v1'", order_by=["metrics.mae_val ASC"]
    )
    return runs.iloc[0]


def save_champion(params, version):
    model = mlflow.sklearn.load_model(f"models:/{params['mlflow']['registered_model_name']}/{version}")
    path = resolve(params["paths"]["model"])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return path


def set_champion(params, version):
    MlflowClient().set_registered_model_alias(params["mlflow"]["registered_model_name"], "champion", str(version))
    save_champion(params, version)


def main():
    params = load_params()
    best = best_v1_run(params)
    name = params["mlflow"]["registered_model_name"]
    version = mlflow.register_model(f"runs:/{best.run_id}/model", name).version
    set_champion(params, version)
    update_findings(
        "tracking",
        {
            "experiment_name": params["mlflow"]["experiment_name"],
            "best_run_id": best.run_id,
            "registered_model_name": name,
            "champion_version": int(version),
        },
        params,
    )
    print(f"registered {name} version {version} from run {best.run_id} mae_val={best['metrics.mae_val']:.1f}")


if __name__ == "__main__":
    main()
