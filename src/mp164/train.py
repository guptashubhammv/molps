import mlflow
import mlflow.sklearn
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

from mp164.cleaning import load_clean_train
from mp164.config import data_sha256, load_params, resolve
from mp164.features import build_pipeline, split_xy


def setup_mlflow(params):
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    mlflow.set_experiment(params["mlflow"]["experiment_name"])


def log_pipeline(pipeline):
    mlflow.sklearn.log_model(pipeline, name="model", serialization_format="cloudpickle")


def train_candidate(spec, train, params, sha):
    x, y = split_xy(train, params)
    x_fit, x_val, y_fit, y_val = train_test_split(
        x, y, test_size=params["split"]["test_size"], random_state=params["split"]["random_state"]
    )
    with mlflow.start_run(run_name=f"v1-{spec['name']}") as run:
        mlflow.set_tags({"stage": "v1", "model_name": spec["name"]})
        mlflow.log_params({"model_type": spec["type"], "data_sha256": sha, "train_rows": len(train)})
        mlflow.log_params(spec["params"])
        pipeline = build_pipeline(spec["type"], spec["params"], params)
        pipeline.fit(x_fit, y_fit)
        mae_val = mean_absolute_error(y_val, pipeline.predict(x_val))
        mlflow.log_metric("mae_val", mae_val)
        pipeline = build_pipeline(spec["type"], spec["params"], params)
        pipeline.fit(x, y)
        log_pipeline(pipeline)
        return run.info.run_id, mae_val


def main():
    params = load_params()
    setup_mlflow(params)
    sha = data_sha256(resolve(params["data"]["train"]))
    train, _ = load_clean_train(params)
    results = [(spec["name"], *train_candidate(spec, train, params, sha)) for spec in params["models"]]
    for name, run_id, mae in sorted(results, key=lambda r: r[2]):
        print(f"{name:15s} {run_id} mae_val={mae:.1f}")


if __name__ == "__main__":
    main()
