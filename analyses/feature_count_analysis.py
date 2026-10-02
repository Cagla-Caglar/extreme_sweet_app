# %%
# xgboost 3.1.3, 4 threads
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, explained_variance_score, f1_score,
                             log_loss, matthews_corrcoef, mean_absolute_error, mean_squared_error, median_absolute_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

DATA_DIR = Path("C:/Users/cagla/Desktop/extreme_sweet_app/data")
OUTPUT_DIR = Path("C:/Users/cagla/Desktop/extreme_sweet_app/analyses/feature_count")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
N_JOBS = 4
FEATURE_COUNTS = {"regression": [10, 25, 50, 100, 200, 307, 500, 1000, 2000, 5000, 9629],
                  "classification": [10, 25, 50, 100, 200, 490, 750, 1000, 2000, 5000, 7362]}

# Tuned (Tables S7 and S12) and default hyperparameters
PARAMETERS = {
    ("regression", "tuned"): dict(objective="reg:squarederror", colsample_bytree=0.6, gamma=0.0, learning_rate=0.03, max_delta_step=4,
                                  max_depth=6, min_child_weight=4, n_estimators=250, subsample=0.8, reg_alpha=0.01, reg_lambda=1.0),
    ("regression", "default"): dict(objective="reg:squarederror"),
    ("classification", "tuned"): dict(objective="binary:logistic", eval_metric="logloss", colsample_bytree=0.6, gamma=0.2,
                                      learning_rate=0.015, max_depth=4, min_child_weight=9, n_estimators=450, reg_alpha=0.01,
                                      reg_lambda=0.1, scale_pos_weight=5, subsample=0.55),
    ("classification", "default"): dict(objective="binary:logistic", eval_metric="logloss"),
}


# Metrics (normalized errors divided by the training target range)
def regression_metrics(y_true, y_pred, target_range):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    rho = spearmanr(y_true, y_pred)[0]
    return {"explained_variance": float(explained_variance_score(y_true, y_pred)),
            "mean_absolute_error": float(mean_absolute_error(y_true, y_pred)),
            "median_absolute_error": float(median_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)), "root_mean_squared_error": rmse,
            "spearman_correlation": 0.0 if np.isnan(rho) else float(rho),
            "normalized_mean_absolute_error": float(mean_absolute_error(y_true, y_pred)) / target_range,
            "normalized_median_absolute_error": float(median_absolute_error(y_true, y_pred)) / target_range,
            "normalized_root_mean_squared_error": rmse / target_range}


def classification_metrics(y_true, y_pred, y_prob):
    return {"accuracy": float(accuracy_score(y_true, y_pred)), "auc": float(roc_auc_score(y_true, y_prob)),
            "average_precision": float(average_precision_score(y_true, y_prob)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro")), "f1_micro": float(f1_score(y_true, y_pred, average="micro")),
            "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")), "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
            "matthews_corrcoef": float(matthews_corrcoef(y_true, y_pred)),
            "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
            "precision_micro": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
            "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
            "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
            "recall_micro": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
            "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0))}


# Data, split and feature ranking
def load(task):
    if task == "regression":
        df = pd.read_csv(DATA_DIR / "sweeteners_with_molecular_descriptors_and_fingerprints.csv")
        ranking = pd.read_csv(DATA_DIR / "weighted_feature_importance.csv").Feature.tolist()
        X, y = df.drop(columns=["Molecule", "Sweetness"]), df["Sweetness"]
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=5)
        return X_train, X_test, y_train, y_test, ranking
    train = pd.read_csv(DATA_DIR / "sweet_nonsweet_train_set.csv")
    test = pd.read_csv(DATA_DIR / "sweet_nonsweet_test_set.csv")
    ranking = pd.read_csv(DATA_DIR / "weighted_feature_importance_classification_with_voting_ensemble.csv").Feature.tolist()
    return (train.drop(columns=["Name", "Class"]), test.drop(columns=["Name", "Class"]),
            train["Class"].astype(int), test["Class"].astype(int), ranking)


# Scaling of Mordred descriptors, fingerprint bits passed through
def make_pipeline(task, params, columns):
    bit_columns = [c for c in columns if "Bit" in c]
    mordred_columns = [c for c in columns if "Bit" not in c]
    preprocess = ColumnTransformer([("mordred_scaling", MinMaxScaler() if task == "regression" else StandardScaler(), mordred_columns),
                                    ("bit_passthrough", "passthrough", bit_columns)],
                                   remainder="drop", verbose_feature_names_out=False)
    kwargs = PARAMETERS[(task, params)]
    model = (XGBRegressor(random_state=5, n_jobs=N_JOBS, **kwargs) if task == "regression"
             else XGBClassifier(random_state=42, n_jobs=N_JOBS, **kwargs))
    return Pipeline([("preprocess", preprocess), ("model", model)])


# 10-fold CV on the training set and test set evaluation for the top-ranked features
def evaluate(task, params, count, X_train, X_test, y_train, y_test, ranking):
    columns = ranking[:count]
    Xa, Xb = X_train[columns], X_test[columns]
    target_range = float(y_train.max() - y_train.min()) if task == "regression" else None
    splits = (KFold(10, shuffle=True, random_state=5).split(Xa) if task == "regression"
              else StratifiedKFold(10, shuffle=True, random_state=42).split(Xa, y_train))
    folds = []
    for tr, va in splits:
        pipe = make_pipeline(task, params, columns).fit(Xa.iloc[tr], y_train.iloc[tr])
        if task == "regression":
            folds.append(regression_metrics(y_train.iloc[va].values, pipe.predict(Xa.iloc[va]), target_range))
        else:
            folds.append(classification_metrics(y_train.iloc[va].values, pipe.predict(Xa.iloc[va]), pipe.predict_proba(Xa.iloc[va])[:, 1]))
    pipe = make_pipeline(task, params, columns).fit(Xa, y_train)
    if task == "regression":
        test = regression_metrics(y_test.values, pipe.predict(Xb), target_range)
    else:
        test = classification_metrics(y_test.values, pipe.predict(Xb), pipe.predict_proba(Xb)[:, 1])
    folds = pd.DataFrame(folds)
    return [{"Task": task, "Parameters": params, "Features": count, "Metric": m, "CV mean": folds[m].mean(),
             "CV SD": folds[m].std(ddof=0), "Test": test[m]} for m in folds.columns]


# %%
# Tables S18 and S19
rows = []
for task, counts in FEATURE_COUNTS.items():
    X_train, X_test, y_train, y_test, ranking = load(task)
    for params in ["tuned", "default"]:
        for count in counts:
            new_rows = evaluate(task, params, count, X_train, X_test, y_train, y_test, ranking)
            rows += new_rows
            key = "r2" if task == "regression" else "auc"
            r = next(x for x in new_rows if x["Metric"] == key)
            print(f"{task} {params} {count}: CV {key} {r['CV mean']:.4f} ± {r['CV SD']:.4f}, test {r['Test']:.4f}", flush=True)
results = pd.DataFrame(rows)
results.to_csv(OUTPUT_DIR / "feature_count_results.csv", index=False)
results[(results.Task == "regression") & (results.Parameters == "tuned")].to_csv(OUTPUT_DIR / "table_S18_regression_feature_count.csv", index=False)
results[(results.Task == "classification") & (results.Parameters == "tuned")].to_csv(OUTPUT_DIR / "table_S19_classification_feature_count.csv", index=False)


# %%
# Figure S13
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3))
for ax, task, key, selected, ylabel in [(axes[0], "regression", "r2", 307, "Regression  R$^2$ (10-fold CV)"),
                                        (axes[1], "classification", "auc", 490, "Classification  AUROC (10-fold CV)")]:
    for params, color, marker, ls, label in [("tuned", "#1f4e79", "o", "-", "Tuned model"), ("default", "#c0504d", "s", "--", "Default model")]:
        g = results[(results.Task == task) & (results.Parameters == params) & (results.Metric == key)].sort_values("Features")
        ax.errorbar(g.Features, g["CV mean"], yerr=g["CV SD"], color=color, marker=marker, ls=ls, capsize=3, lw=1.6, ms=6, label=label)
    ax.axvline(selected, color="black", ls=":", lw=1.2)
    ax.set_xscale("log")
    ax.set_xlabel("Number of retained features")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", frameon=False)
for ax, label in zip(axes, "AB"):
    ax.text(-0.15, 1.05, label, transform=ax.transAxes, fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "Figure_S13_feature_count.png", dpi=300)
plt.close(fig)
