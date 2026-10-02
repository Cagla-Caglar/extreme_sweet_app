# %%
# SMILES-derived descriptors: RDKit 2026.03.6, Mordred 1.2.0
# Conformer-derived descriptors: classification dataset (rdkit-pypi 2022.9.5, Mordred 1.2.0)
from pathlib import Path

import numpy as np
import pandas as pd
import rdkit
import mordred
from rdkit import Chem
from mordred import Calculator, descriptors

np.seterr(over="raise", invalid="raise")

DATA_DIR = Path("C:/Users/cagla/Desktop/extreme_sweet_app/data")
TANG_TABLE_S1 = Path("C:/Users/cagla/Desktop/foods-12-02563-s001/foods-2444588 - Table S1.xlsx")
OUTPUT_DIR = Path("C:/Users/cagla/Desktop/extreme_sweet_app/analyses/descriptor_source_comparison")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TOLERANCE = 1e-9
RETAINED_FEATURES = 490

print(f"rdkit {rdkit.__version__}, mordred {mordred.__version__}")


def handle_large_values(x):
    try:
        if isinstance(x, (int, float, np.integer, np.floating)):
            xv = float(x)
            if np.isinf(xv) or abs(xv) > 1e10:
                return np.nan
            return xv
        return x
    except (OverflowError, TypeError, ValueError):
        return np.nan


# Mordred 2D descriptors from SMILES (quaternary ammonium nitrogen as [N+])
table = pd.read_excel(TANG_TABLE_S1)
calc = Calculator(descriptors, ignore_3D=True)
smiles_rows, charged = {}, []
for row in table.itertuples(index=False):
    mol = Chem.MolFromSmiles(row.SMILES)
    if mol is None:
        mol = Chem.MolFromSmiles(row.SMILES.replace("[N]", "[N+]"))
        charged.append(int(row.Number))
    values = calc(mol).fill_missing().asdict()
    smiles_rows[int(row.Number)] = {k: handle_large_values(v) for k, v in values.items()}
smiles = pd.DataFrame.from_dict(smiles_rows, orient="index").astype(np.float64).replace([np.inf, -np.inf], np.nan)
print(f"Quaternary nitrogen written as [N+] for compounds {charged}")

# Conformer-derived descriptors
conformer = pd.concat([pd.read_csv(DATA_DIR / "sweet_nonsweet_train_set.csv"), pd.read_csv(DATA_DIR / "sweet_nonsweet_test_set.csv")])
conformer.index = [int(str(name).split("_")[0]) for name in conformer["Name"]]
columns = [c for c in conformer.columns if c not in ("Name", "Class") and "Bit" not in c]
retained = set(pd.read_csv(DATA_DIR / "weighted_feature_importance_classification_with_voting_ensemble.csv").Feature.head(RETAINED_FEATURES))

# Table S3
diff = (conformer[columns].astype(np.float64) - smiles.loc[conformer.index, columns]).abs()
comparable = int(np.isfinite(diff.values).sum())
identical = int((diff.values <= TOLERANCE).sum())
rows = []
for c in columns:
    affected = int((diff[c] > TOLERANCE).sum())
    if affected:
        rows.append({"Descriptor": c, "Maximum absolute difference": diff[c].max(), "Mean absolute difference": diff[c].mean(),
                     "Compounds affected": affected, "Retained": "yes" if c in retained else "no"})
table_s3 = pd.DataFrame(rows).sort_values("Maximum absolute difference", ascending=False)
table_s3.to_csv(OUTPUT_DIR / "table_S3_conformer_vs_smiles_descriptors.csv", index=False)

print(f"Comparable values: {comparable} across {len(columns)} descriptors")
print(f"Identical within {TOLERANCE:g}: {identical} ({100 * identical / comparable:.2f}%)")
print(f"Descriptors differing: {len(table_s3)}, of which retained: {int((table_s3.Retained == 'yes').sum())}")
print(table_s3.round({"Maximum absolute difference": 4, "Mean absolute difference": 5}).to_string(index=False))
