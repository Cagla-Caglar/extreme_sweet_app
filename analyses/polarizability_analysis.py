# %%
import re
from pathlib import Path

import numpy as np
import pandas as pd

GAUSSIAN_ROOT = Path("C:/Users/cagla/Desktop")
SPECTRAL_DATABASE_DIR = GAUSSIAN_ROOT / "spectral_database"
RESULTS_DIR = GAUSSIAN_ROOT / "results"
TANG_TABLE_S2 = GAUSSIAN_ROOT / "foods-12-02563-s001" / "foods-2444588 - Table S2.xlsx"
DATA_DIR = Path("C:/Users/cagla/Desktop/extreme_sweet_app/data")
FILE_PATTERN = re.compile(r"^\d+_[\w-]+\.inp\.out_\d+$")

# B3LYP/3-21G calculations
EXTRA_COMPOUNDS = [
    (181, "dulcoside_A", RESULTS_DIR / "dulcoside-a.inp.out_173347"),
    (182, "rebaudioside_C", RESULTS_DIR / "reba-c.inp.out_173343"),
    (186, "glycyrrhizin", RESULTS_DIR / "gly.inp.out_173349"),
    (235, "stevioside", RESULTS_DIR / "stev.inp.out_173346"),
    (248, "rebaudioside_E", RESULTS_DIR / "reba-e.inp.out_173340"),
    (254, "rebaudioside_A", RESULTS_DIR / "reba-a.inp.out_173337"),
    (259, "rebaudioside_B", RESULTS_DIR / "reba-b.inp.out_173339"),
    (260, "rebaudioside_D", RESULTS_DIR / "reba-d.inp.out_173342"),
    (269, "osladin", RESULTS_DIR / "osl.inp.out_173350"),
]

# PubChem conformer calculations
PUBCHEM_CONFORMERS = [
    ("Lactulose", 13, GAUSSIAN_ROOT / "aralık 2023" / "lactulose.inp.out_174335"),
    ("Turanose", 22, GAUSSIAN_ROOT / "aralık 2023" / "turanose.inp.out_174325"),
    ("Mannitol", 30, RESULTS_DIR / "mannitol-har.out-171173"),
    ("Mannose", 33, GAUSSIAN_ROOT / "aralık 2023" / "mannose.inp.out_174327"),
    ("Isomalt", 34, RESULTS_DIR / "isomalt.inp.out_173097"),
    ("Meso-erythritol", 41, RESULTS_DIR / "erythritol.inp.out_173087"),
    ("Maltitol", 48, RESULTS_DIR / "maltitol-tek.inp.out_173089"),
    ("Xylitol", 50, RESULTS_DIR / "xylitol.inp.out_173093"),
    ("Sucrose", 51, GAUSSIAN_ROOT / "aralık 2023" / "sucrose.inp.out_174328"),
    ("Acesulfame (neutral form)", 229, RESULTS_DIR / "acesulfame.inp.out_173091"),
    ("Aspartame", 234, GAUSSIAN_ROOT / "aralık 2023" / "aspartame.inp.out_174323"),
    ("Dulcin", 241, RESULTS_DIR / "dulcin.inp.out_173098"),
    ("Sucralose", 277, RESULTS_DIR / "sucralose.inp.out_173095"),
    ("Hernandulcin", 296, GAUSSIAN_ROOT / "aralık 2023" / "hernandulcin.inp.out_174322"),
    ("Alitame", 303, RESULTS_DIR / "alt3.out-173122"),
    ("Neotame", 309, RESULTS_DIR / "neotame-tek.inp.out_173094"),
]
ATOMIC_WEIGHTS = {1: 1.008, 5: 10.81, 6: 12.011, 7: 14.007, 8: 15.999, 9: 18.998, 11: 22.990, 15: 30.974, 16: 32.06, 17: 35.45,
                  19: 39.098, 35: 79.904, 53: 126.90}
TENSOR_COLUMNS = ["XX", "XY", "XZ", "YX", "YY", "YZ", "ZX", "ZY", "ZZ"]


# Polarizability tensor (high-precision block), level of theory, electrons, molecular weight
def read_gaussian(path):
    text = Path(path).read_text(encoding="latin-1", errors="replace")
    lines = text.splitlines()
    blocks = [np.array([float(v.replace("D", "E")) for v in re.findall(r"[-+]?\d+\.\d+D[-+]\d+", line + lines[i + 1])[:6]])
              for i, line in enumerate(lines) if line.startswith(" Polarizability=")]
    if not blocks:
        return None
    xx, xy, yy, xz, yz, zz = blocks[-1]
    tensor = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    route = []
    for i, line in enumerate(lines):
        if line.startswith(" #"):
            j = i
            while not lines[j].startswith(" ----"):
                route.append(lines[j].strip())
                j += 1
            break
    level = re.search(r"(?i)\b(b3lyp)\s*/\s*([\w\-\+\(\),\*]+)", "".join(route))
    basis = level.group(2)
    depth = 0
    for k, ch in enumerate(basis):
        depth += (ch == "(") - (ch == ")")
        if depth < 0:
            basis = basis[:k]
            break
    electrons = re.findall(r"(\d+) alpha electrons\s+(\d+) beta electrons", text)[-1]
    header = "Standard orientation:" if "Standard orientation:" in text else "Input orientation:"
    start = max(i for i, line in enumerate(lines) if header in line) + 5
    atomic_numbers = []
    while not lines[start].startswith(" ----"):
        atomic_numbers.append(int(lines[start].split()[1]))
        start += 1
    molecular_weight = 0.0
    for z in atomic_numbers:
        molecular_weight += ATOMIC_WEIGHTS[z]
    basis = basis.rstrip(",").upper().replace("(D,P)", "(d,p)")
    return {"tensor": tensor, "level": f"{level.group(1).upper()}/{basis}",
            "electrons": int(electrons[0]) + int(electrons[1]), "molecular_weight": molecular_weight}


# Tensor-derived quantities
def tensor_quantities(tensor):
    e1, e2, e3 = np.sort(np.linalg.eigvalsh(tensor))
    return {"XX-YY": tensor[0, 0] - tensor[1, 1], "YY-ZZ": tensor[1, 1] - tensor[2, 2], "XX-ZZ": tensor[0, 0] - tensor[2, 2],
            "Anisotropy": np.sqrt(0.5 * ((e1 - e2) ** 2 + (e2 - e3) ** 2 + (e3 - e1) ** 2)), "Trace": np.trace(tensor),
            "Determinant": np.linalg.det(tensor), "Eigenvalue1": e1, "Eigenvalue2": e2, "Eigenvalue3": e3, "EigenRange": e3 - e1}


# Polarizability dataset
sources = [(int(re.match(r"^(\d+)_([\w-]+)", f.name).group(1)), re.match(r"^(\d+)_([\w-]+)", f.name).group(2), f)
           for f in sorted(SPECTRAL_DATABASE_DIR.iterdir()) if FILE_PATTERN.match(f.name)]
sources += EXTRA_COMPOUNDS

records, controls, without_polarizability = [], [], []
for order, name, path in sources:
    g = read_gaussian(path)
    if g is None:
        without_polarizability.append(path.name)
        continue
    t = g["tensor"]
    records.append({"Molecule": f"{order}-{name}", "Order": order, **dict(zip(TENSOR_COLUMNS, t.ravel())), **tensor_quantities(t),
                    "BasisSet": g["level"]})
    controls.append({"Order": order, "Electrons": g["electrons"], "MolecularWeight": g["molecular_weight"]})

dataset = pd.DataFrame(records).sort_values("Order").reset_index(drop=True)
sweetness = pd.read_excel(TANG_TABLE_S2, sheet_name="Table S2")[["ID", "logSw"]]
dataset = dataset.merge(sweetness, left_on="Order", right_on="ID", how="left").drop(columns="ID")
dataset = dataset.rename(columns={"logSw": "Sweetness (logSw)"})
dataset = dataset[[c for c in dataset.columns if c != "BasisSet"] + ["BasisSet"]]
dataset.to_csv(DATA_DIR / "sweeteners_polarizability_dataset.csv", index=False)
pd.DataFrame(controls).sort_values("Order").to_csv(DATA_DIR / "polarizability_control_variables.csv", index=False)

# PubChem conformer tensors
pubchem = []
for compound, order, path in PUBCHEM_CONFORMERS:
    g = read_gaussian(path)
    pubchem.append({"Compound": compound, "Order": order, "File": path.name, "BasisSet": g["level"],
                    **dict(zip(TENSOR_COLUMNS, g["tensor"].ravel()))})
pd.DataFrame(pubchem).to_csv(DATA_DIR / "polarizability_pubchem_conformers.csv", index=False)

print(f"Compounds: {len(dataset)}")
print(f"Files without a polarizability tensor: {len(without_polarizability)}")
print(dataset.BasisSet.value_counts().to_string())
symmetry = max((dataset.XY - dataset.YX).abs().max(), (dataset.XZ - dataset.ZX).abs().max(), (dataset.YZ - dataset.ZY).abs().max())
print(f"Max off-diagonal asymmetry: {symmetry:.3e}")


# %%
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu, spearmanr
from statsmodels.stats.multitest import multipletests

DATA_DIR = Path("C:/Users/cagla/Desktop/extreme_sweet_app/data")
OUTPUT_DIR = Path("C:/Users/cagla/Desktop/extreme_sweet_app/analyses/polarizability")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
Y = "Sweetness (logSw)"
FEATURES = {"Third eigenvalue": "Eigenvalue3", "Trace": "Trace", "Eigenvalue range": "EigenRange", "Anisotropy": "Anisotropy",
            "Determinant": "Determinant", "Second eigenvalue": "Eigenvalue2", "First eigenvalue": "Eigenvalue1"}
GROUPS = ["Low", "Medium", "High"]
COMPARISONS = [("Low", "Medium"), ("Low", "High"), ("Medium", "High")]


# Spearman correlation, tertiles, Kruskal-Wallis, Mann-Whitney, Cliff's delta
def cliff_delta(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return float(np.sign(x[:, None] - y[None, :]).sum() / (len(x) * len(y)))


def tertiles(y):
    lo, hi = y.quantile(1 / 3), y.quantile(2 / 3)
    return pd.cut(y, bins=[y.min() - 0.001, lo, hi, y.max() + 0.001], labels=GROUPS), (float(lo), float(hi))


def analyse(df):
    y = df[Y]
    correlations = []
    for name, column in FEATURES.items():
        rho, p = spearmanr(df[column], y)
        correlations.append({"Feature": name, "Spearman rho": rho, "p": p})
    correlations = pd.DataFrame(correlations)
    correlations["p (BH)"] = multipletests(correlations.p, method="fdr_bh")[1]
    category, thresholds = tertiles(y)
    groups = []
    for name, column in FEATURES.items():
        data = {g: df.loc[category == g, column].values for g in GROUPS}
        h, p = kruskal(*[data[g] for g in GROUPS])
        n = sum(len(v) for v in data.values())
        row = {"Feature": name, "H": h, "p": p, "eta2": (h - len(GROUPS) + 1) / (n - len(GROUPS))}
        tests = [(a, b, *mannwhitneyu(data[a], data[b], alternative="two-sided"), cliff_delta(data[a], data[b])) for a, b in COMPARISONS]
        adjusted = multipletests([t[3] for t in tests], method="fdr_bh")[1]
        for (a, b, u, p_u, delta), p_adj in zip(tests, adjusted):
            key = f"{a} vs {b}"
            row.update({f"U {key}": u, f"p {key}": p_u, f"p (BH) {key}": p_adj, f"Cliff delta {key}": delta})
        largest = max(COMPARISONS, key=lambda c: abs(row[f"Cliff delta {c[0]} vs {c[1]}"]))
        row["Largest Cliff delta"] = row[f"Cliff delta {largest[0]} vs {largest[1]}"]
        row["Largest Cliff delta comparison"] = f"{largest[0]} vs {largest[1]}"
        groups.append(row)
    sizes = [int((category == g).sum()) for g in GROUPS]
    return correlations, pd.DataFrame(groups), thresholds, sizes


# Tables 2 and 3: all compounds and 6-311++G(d,p) subset
dataset = pd.read_csv(DATA_DIR / "sweeteners_polarizability_dataset.csv")
subsets = {"all_276": dataset, "6-311++G(d,p)_267": dataset[dataset.BasisSet == "B3LYP/6-311++G(d,p)"].reset_index(drop=True)}
for label, df in subsets.items():
    correlations, groups, thresholds, sizes = analyse(df)
    correlations.to_csv(OUTPUT_DIR / f"table_2_spearman_{label}.csv", index=False)
    groups.to_csv(OUTPUT_DIR / f"table_3_group_comparison_{label}.csv", index=False)
    print(f"\n{label}: n = {len(df)}, tertile thresholds = {thresholds[0]:.3f} and {thresholds[1]:.3f}, group sizes = {sizes}")
    print(correlations.round({"Spearman rho": 3}).to_string(index=False))
    print(groups[["Feature", "H", "p", "eta2", "Largest Cliff delta", "Largest Cliff delta comparison", "p (BH) Low vs High"]]
          .round({"H": 3, "eta2": 3, "Largest Cliff delta": 3}).to_string(index=False))


# %%
# Tables S15 and S16: SMILES-derived vs PubChem conformers
TENSOR_COLUMNS = ["XX", "XY", "XZ", "YX", "YY", "YZ", "ZX", "ZY", "ZZ"]


def tensor_of(row):
    return np.array([[row.XX, row.XY, row.XZ], [row.YX, row.YY, row.YZ], [row.ZX, row.ZY, row.ZZ]], dtype=float)


def invariants(tensor):
    e1, e2, e3 = np.sort(np.linalg.eigvalsh(tensor))
    return {"Anisotropy": np.sqrt(0.5 * ((e1 - e2) ** 2 + (e2 - e3) ** 2 + (e3 - e1) ** 2)), "Trace": np.trace(tensor),
            "Determinant": np.linalg.det(tensor), "Eigenvalue1": e1, "Eigenvalue2": e2, "Eigenvalue3": e3, "EigenRange": e3 - e1}


pubchem = pd.read_csv(DATA_DIR / "polarizability_pubchem_conformers.csv")
pairs = []
alternative = dataset.copy()
for _, p in pubchem.iterrows():
    smiles_row = dataset[dataset.Order == p.Order].iloc[0]
    a, b = invariants(tensor_of(smiles_row)), invariants(tensor_of(p))
    iso_s, iso_p = a["Trace"] / 3, b["Trace"] / 3
    pairs.append({"Compound": p.Compound, "Isotropic alpha SMILES": iso_s, "Isotropic alpha PubChem": iso_p,
                  "Isotropic difference (%)": 100 * abs(iso_p - iso_s) / iso_s,
                  "Anisotropy SMILES": a["Anisotropy"], "Anisotropy PubChem": b["Anisotropy"],
                  "Anisotropy difference (%)": 100 * abs(b["Anisotropy"] - a["Anisotropy"]) / a["Anisotropy"]})
    index = alternative.index[alternative.Order == p.Order][0]
    for column, value in b.items():
        alternative.at[index, column] = value
table_s15 = pd.DataFrame(pairs)
table_s15.to_csv(OUTPUT_DIR / "table_S15_smiles_vs_pubchem_conformers.csv", index=False)
print(table_s15.round(2).to_string(index=False))
print(f"Mean isotropic difference {table_s15['Isotropic difference (%)'].mean():.2f}%, maximum {table_s15['Isotropic difference (%)'].max():.2f}%")
print(f"Mean anisotropy difference {table_s15['Anisotropy difference (%)'].mean():.2f}%, maximum {table_s15['Anisotropy difference (%)'].max():.2f}%")

c0, g0, _, _ = analyse(dataset)
c1, g1, _, _ = analyse(alternative)
c0, c1, g0, g1 = (x.set_index("Feature") for x in (c0, c1, g0, g1))
table_s16 = []
for feature in FEATURES:
    delta_cliff = max(abs(g1.loc[feature, f"Cliff delta {a} vs {b}"] - g0.loc[feature, f"Cliff delta {a} vs {b}"]) for a, b in COMPARISONS)
    table_s16.append({"Feature": feature, "rho SMILES": c0.loc[feature, "Spearman rho"], "rho PubChem": c1.loc[feature, "Spearman rho"],
                      "Delta rho": abs(c1.loc[feature, "Spearman rho"] - c0.loc[feature, "Spearman rho"]),
                      "eta2 SMILES": g0.loc[feature, "eta2"], "eta2 PubChem": g1.loc[feature, "eta2"],
                      "Delta eta2": abs(g1.loc[feature, "eta2"] - g0.loc[feature, "eta2"]), "Largest delta Cliff": delta_cliff})
table_s16 = pd.DataFrame(table_s16)
table_s16.to_csv(OUTPUT_DIR / "table_S16_conformer_sensitivity.csv", index=False)
print(table_s16.round(4).to_string(index=False))


# %%
# Table S17: partial Spearman correlation (electrons, molecular weight)
import math

from scipy import stats


def partial_spearman(x, y, z):
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    rxy, rxz, ryz = stats.pearsonr(rx, ry)[0], stats.pearsonr(rx, rz)[0], stats.pearsonr(ry, rz)[0]
    r = (rxy - rxz * ryz) / math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    df = len(x) - 3
    t = r * math.sqrt(df / (1 - r ** 2))
    return r, 2 * stats.t.sf(abs(t), df)


controls = pd.read_csv(DATA_DIR / "polarizability_control_variables.csv")
merged = dataset.merge(controls, on="Order")
table_s17 = []
for control, label in [("Electrons", "Number of electrons"), ("MolecularWeight", "Molecular weight")]:
    rows = []
    for name, column in FEATURES.items():
        r, p = partial_spearman(merged[column].values, merged[Y].values, merged[control].values)
        rows.append({"Control": label, "Feature": name, "Partial Spearman rho": r, "p": p})
    rows = pd.DataFrame(rows)
    rows["p (BH)"] = multipletests(rows.p, method="fdr_bh")[1]
    table_s17.append(rows)
table_s17 = pd.concat(table_s17, ignore_index=True)
table_s17.to_csv(OUTPUT_DIR / "table_S17_partial_correlation.csv", index=False)
print(table_s17.round({"Partial Spearman rho": 3, "p (BH)": 3}).to_string(index=False))


# %%
# Figure 5
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

JITTER_SEED = 42
category, _ = tertiles(dataset[Y])
groups = pd.read_csv(OUTPUT_DIR / "table_3_group_comparison_all_276.csv").set_index("Feature")
panels = [("Eigenvalue3", "Third eigenvalue", "Third eigenvalue (a.u.)", 1.0),
          ("Trace", "Trace", "Trace (a.u.)", 1.0),
          ("Determinant", "Determinant", "Determinant (10$^{8}$ a.u.$^{3}$)", 1e-8)]
colors = ["#deebf7", "#6baed6", "#08519c"]
rng = np.random.default_rng(JITTER_SEED)
fig, axes = plt.subplots(1, 3, figsize=(10, 5.5))
for k, (ax, (column, name, ylabel, scale)) in enumerate(zip(axes, panels)):
    data = [dataset.loc[category == g, column].values * scale for g in GROUPS]
    box = ax.boxplot(data, widths=0.6, whis=1.5, showfliers=False, patch_artist=True,
                     medianprops=dict(color="black", lw=1.2), boxprops=dict(lw=1.0), whiskerprops=dict(lw=1.2), capprops=dict(lw=1.2))
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
    for i, d in enumerate(data, start=1):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d, s=4, color="black", alpha=0.35, zorder=3, lw=0)
    row = groups.loc[name]
    ax.text(0.5, 0.97, f"$\\eta^2$ = {row.eta2:.3f}\nCliff's $\\delta$ = {row['Largest Cliff delta']:.3f}\n$p$ < 0.001",
            transform=ax.transAxes, ha="center", va="top", fontsize=10)
    ax.set_ylim(top=max(d.max() for d in data) * 1.3)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(GROUPS)
    ax.set_xlabel("Sweetness tertile")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#eeeeee")
    ax.set_axisbelow(True)
    ax.text(-0.35, 1.08, "ABC"[k], transform=ax.transAxes, fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "Figure_5_polarizability_by_sweetness_tertile.png", dpi=300, facecolor="white")
plt.close(fig)
