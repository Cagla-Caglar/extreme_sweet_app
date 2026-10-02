# %%
# xgboost 2.0.3
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    explained_variance_score, mean_absolute_error, mean_absolute_percentage_error,
    median_absolute_error, r2_score, mean_squared_error, make_scorer
)
from scipy.stats import spearmanr
from xgboost import XGBRegressor
from joblib import dump


class XGBRegressorWithEarlyStopping(XGBRegressor):
    def __init__(
        self,
        *,
        validation_fraction=0.1,
        early_stopping_rounds=10,
        eval_metric="rmse",
        split_random_state=5,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.validation_fraction = validation_fraction
        self.early_stopping_rounds = early_stopping_rounds
        self.eval_metric = eval_metric
        self.split_random_state = split_random_state

    def fit(self, X, y, **kwargs):
        X_tr, X_val, y_tr, y_val = train_test_split(
            X,
            y,
            test_size=self.validation_fraction,
            random_state=self.split_random_state,
        )
        return super().fit(
            X_tr,
            y_tr,
            eval_set=[(X_val, y_val)],
            eval_metric=self.eval_metric,
            early_stopping_rounds=self.early_stopping_rounds,
            verbose=False,
            **kwargs,
        )


def normalized_metric(metric_func, y_true, y_pred):
    return metric_func(y_true, y_pred) / TRAIN_TARGET_RANGE


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def spearman_corr(y_true, y_pred):
    return spearmanr(y_true, y_pred)[0]


# Load the dataset
df = pd.read_csv("filtered_sweeteners_data_307_features.csv")

# Split features and target
X = df.iloc[:, 1:-1]
y = df["Sweetness"]

# Feature groups
bit_columns = [col for col in X.columns if "Bit" in col]
mordred_columns = [col for col in X.columns if "Bit" not in col]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=5
)
TRAIN_TARGET_RANGE = float(y_train.max() - y_train.min())

# Scaling methods
scalers = {
    "StandardScaler": StandardScaler(),
    "MinMaxScaler": MinMaxScaler(),
    "RobustScaler": RobustScaler(),
}

param_dist = {
    "model__n_estimators": [200, 250, 300, 350, 400],
    "model__max_depth": [4, 5, 6, 7],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.07],
    "model__subsample": [0.6, 0.7, 0.8],
    "model__colsample_bytree": [0.6, 0.7, 0.8],
    "model__gamma": [0, 0.1, 0.2, 0.3],
    "model__reg_alpha": [0.01, 0.05, 0.1, 0.5],
    "model__reg_lambda": [1, 1.5, 2, 2.5],
    "model__min_child_weight": [1, 2, 3, 4],
    "model__max_delta_step": [0, 1, 2, 3, 4, 5],
}

scoring = {
    "explained_variance": make_scorer(explained_variance_score),
    "mean_absolute_error": make_scorer(mean_absolute_error, greater_is_better=False),
    "mean_absolute_percentage_error": make_scorer(mean_absolute_percentage_error, greater_is_better=False),
    "median_absolute_error": make_scorer(median_absolute_error, greater_is_better=False),
    "r2": make_scorer(r2_score),
    "root_mean_squared_error": make_scorer(rmse, greater_is_better=False),
    "spearman_correlation": make_scorer(spearman_corr),
    "normalized_mean_absolute_error": make_scorer(
        lambda yt, yp: normalized_metric(mean_absolute_error, yt, yp),
        greater_is_better=False,
    ),
    "normalized_median_absolute_error": make_scorer(
        lambda yt, yp: normalized_metric(median_absolute_error, yt, yp),
        greater_is_better=False,
    ),
    "normalized_root_mean_squared_error": make_scorer(
        lambda yt, yp: normalized_metric(rmse, yt, yp),
        greater_is_better=False,
    ),
}

best_score = -np.inf
best_scaler = None
best_model = None
best_hyperparams = None

for scaler_name, scaler in scalers.items():
    print(f"\n-- Analyzing with {scaler_name} --")

    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled.loc[:, mordred_columns] = scaler.fit_transform(X_train_scaled[mordred_columns])
    X_test_scaled.loc[:, mordred_columns] = scaler.transform(X_test_scaled[mordred_columns])

    xgb_model = XGBRegressorWithEarlyStopping(
        objective="reg:squarederror",
        random_state=5,
        validation_fraction=0.1,
        early_stopping_rounds=10,
        eval_metric="rmse",
        split_random_state=5,
    )

    pipe = Pipeline(
        steps=[
            ("model", xgb_model),
        ]
    )

    random_search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=param_dist,
        n_iter=300,
        scoring=scoring,
        refit="r2",
        cv=10,
        verbose=1,
        random_state=42,
        n_jobs=-1,
        return_train_score=False,
    )

    random_search.fit(X_train_scaled, y_train)

    print(f"Optimal Hyperparameters ({scaler_name}): {random_search.best_params_}")
    current_model = random_search.best_estimator_
    best_iter = current_model.named_steps["model"].best_iteration
    print(f"Best iteration number ({scaler_name}): {best_iter}")

    mean_r2 = random_search.best_score_
    print(f"\n=== Cross-validation Results (10-fold, from search) ===")
    print(f"Cross-validation - r2: {mean_r2:.4f}")

    if mean_r2 > best_score:
        best_score = mean_r2
        best_scaler = scaler_name
        best_model = current_model
        best_hyperparams = random_search.best_params_

print(f"\nBest scaling method: {best_scaler} (R^2: {best_score:.4f})")
print(f"Best hyperparameters: {best_hyperparams}")

scaler = scalers[best_scaler]
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled.loc[:, mordred_columns] = scaler.fit_transform(X_train_scaled[mordred_columns])
X_test_scaled.loc[:, mordred_columns] = scaler.transform(X_test_scaled[mordred_columns])

best_model.fit(X_train_scaled, y_train)
y_pred = best_model.predict(X_test_scaled)

r2 = r2_score(y_test, y_pred)
print(f"Test Set R^2: {r2:.4f}")

test_metrics = {
    "explained_variance": explained_variance_score(y_test, y_pred),
    "mean_absolute_error": mean_absolute_error(y_test, y_pred),
    "mean_absolute_percentage_error": mean_absolute_percentage_error(y_test, y_pred),
    "median_absolute_error": median_absolute_error(y_test, y_pred),
    "r2": r2,
    "root_mean_squared_error": rmse(y_test, y_pred),
    "spearman_correlation": spearman_corr(y_test, y_pred),
    "normalized_mean_absolute_error": mean_absolute_error(y_test, y_pred) / TRAIN_TARGET_RANGE,
    "normalized_median_absolute_error": median_absolute_error(y_test, y_pred) / TRAIN_TARGET_RANGE,
    "normalized_root_mean_squared_error": rmse(y_test, y_pred) / TRAIN_TARGET_RANGE,
}

print("\n=== Test Set Results ===")
for metric, value in test_metrics.items():
    print(f"Test - {metric}: {value:.4f}")

dump(best_model, f"best_xgboost_regressor_model_with_filtered_features_{best_scaler}.joblib")
