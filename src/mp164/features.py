from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODELS = {
    "ridge": Ridge,
    "random_forest": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
}


def feature_columns(params):
    return params["columns"]["numeric"] + params["columns"]["categorical"]


def build_preprocessor(params):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = OneHotEncoder(handle_unknown="ignore")
    return ColumnTransformer(
        [
            ("numeric", numeric, params["columns"]["numeric"]),
            ("categorical", categorical, params["columns"]["categorical"]),
        ]
    )


def build_pipeline(model_type, model_params, params):
    model = MODELS[model_type](**model_params)
    return Pipeline([("preprocess", build_preprocessor(params)), ("model", model)])


def split_xy(df, params):
    return df[feature_columns(params)], df[params["columns"]["target"]]
