# %%
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA_DIR = Path("C:/Users/cagla/Desktop/extreme_sweet_app/data")
OUTPUT_DIR = Path("C:/Users/cagla/Desktop/extreme_sweet_app/analyses/feature_correlation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TOP_K = 25
HIGH_CORRELATION = 0.90

# Selected features in importance order (307 regression, 490 classification)
regression = pd.read_csv(DATA_DIR / "filtered_sweeteners_data_307_features.csv")
train = pd.read_csv(DATA_DIR / "filtered_sweet_nonsweet_class_train_set.csv")
test = pd.read_csv(DATA_DIR / "filtered_sweet_nonsweet_class_test_set.csv")
regression_features = [c for c in regression.columns if c not in ("Molecule", "Sweetness")]
classification_features = [c for c in train.columns if c not in ("Name", "Class")]

# Spearman correlation matrices (all compounds)
matrices = {
    "regression": regression[regression_features].corr(method="spearman"),
    "classification": pd.concat([train, test])[classification_features].corr(method="spearman"),
}


# Median |rho| and share of pairs above 0.90
def summarize(corr):
    upper = np.abs(corr.values[np.triu_indices(corr.shape[0], k=1)])
    pairs = len(upper)
    upper = upper[~np.isnan(upper)]
    return {"pairs": pairs, "median |rho|": float(np.median(upper)),
            f"pairs with |rho| > {HIGH_CORRELATION} (%)": float(100 * (upper > HIGH_CORRELATION).mean())}


rows = []
for task, corr in matrices.items():
    corr.to_csv(OUTPUT_DIR / f"spearman_matrix_{task}.csv")
    rows.append({"Model": task, "Features": "all", **summarize(corr)})
    rows.append({"Model": task, "Features": f"top {TOP_K}", **summarize(corr.iloc[:TOP_K, :TOP_K])})
summary = pd.DataFrame(rows)
summary.to_csv(OUTPUT_DIR / "correlation_summary.csv", index=False)
print(summary.round(2).to_string(index=False))


# %%
# Figure S10
fig, axes = plt.subplots(2, 2, figsize=(19, 17.5), gridspec_kw={"wspace": 0.35, "hspace": 0.35})
panels = [(axes[0, 0], "regression", None, f"A  Regression, all {len(regression_features)} features"),
          (axes[0, 1], "regression", TOP_K, f"B  Regression, {TOP_K} most important features"),
          (axes[1, 0], "classification", None, f"C  Classification, all {len(classification_features)} features"),
          (axes[1, 1], "classification", TOP_K, f"D  Classification, {TOP_K} most important features")]
for ax, task, k, title in panels:
    m = matrices[task].iloc[:k, :k] if k else matrices[task]
    image = ax.imshow(m.values, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="nearest")
    ax.set_title(title, loc="left", fontsize=16)
    if k:
        ax.set_xticks(range(k))
        ax.set_yticks(range(k))
        ax.set_xticklabels(m.columns, rotation=90, fontsize=10)
        ax.set_yticklabels(m.index, fontsize=10)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("Features (ordered by importance)", fontsize=14)
        ax.set_ylabel("Features (ordered by importance)", fontsize=14)
colorbar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.04)
colorbar.set_label("Spearman ρ", fontsize=14)
fig.savefig(OUTPUT_DIR / "Figure_S10_feature_correlation.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
