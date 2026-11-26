from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

from mp164.cleaning import clean_features
from mp164.config import load_params, resolve
from mp164.features import feature_columns


def main():
    params = load_params()
    mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
    model = mlflow.sklearn.load_model(f"models:/{params['mlflow']['registered_model_name']}@champion")
    holdout = pd.read_csv(resolve(params["data"]["holdout"]))
    features = clean_features(holdout, params, params["cleaning"]["spelling"]["levels"])
    predictions = pd.DataFrame(
        {"record_id": holdout[params["columns"]["id"]], "prediction": model.predict(features[feature_columns(params)]).round(2)}
    )
    path = resolve(params["paths"]["predictions"])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(path, index=False)
    print(f"wrote {len(predictions)} predictions to {path}")


if __name__ == "__main__":
    main()
