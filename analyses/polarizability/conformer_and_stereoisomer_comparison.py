"""Conformer and stereoisomer comparison of the polarizability quantities.

The script reproduces the two comparisons reported in Additional file 1.

Table S14  isotropic polarizability and anisotropy of each compound obtained from
           the structure used in the analyses and from the alternative structure
           (a PubChem conformer for 14 compounds, the other stereoisomer for 46)

Table S15  Spearman coefficients, eta squared values and Cliff's delta values of
           the whole dataset when the alternative structures replace the
           structures used in the analyses

The polarizability tensors of the alternative structures are read from the
Gaussian output files, so the paths below have to point to the local copies of
those files.
"""

from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import kruskal, spearmanr

HERE = Path(__file__).resolve().parent

# the dataset of the 288 compounds, provided in this folder
DATASET = HERE / "sweeteners_polarizability_dataset.csv"

# the dataset calculated before the stereoisomers of the 46 compounds were
# corrected, provided in this folder
ALTERNATIVE_DATASET = HERE / "polarizability_dataset_alternative_stereoisomers.csv"

# the Gaussian output files of the 14 compounds calculated from PubChem conformers
PUBCHEM_OUTPUT_DIR = Path("pubchem_conformer_outputs")
PUBCHEM_FILES = {
    3: "galactose.inp.out_174334",
    13: "lactulose.inp.out_174335",
    24: "glucose.inp.out_174332",
    28: "tagatose.inp.out_173100",
    30: "mannitol-har.out-171173",
    41: "erythritol.inp.out_173087",
    47: "allulose.inp.out_174329",
    48: "maltitol-tek.inp.out_173089",
    229: "acesulfame.inp.out_173091",
    234: "aspartame.inp.out_174323",
    241: "dulcin.inp.out_173098",
    277: "sucralose.inp.out_173095",
    296: "hernandulcin.inp.out_174322",
    303: "alt3.out-173122",
}

CONFORMER_IDS = [3, 13, 24, 28, 30, 41, 47, 48, 229, 234, 241, 277, 296, 303]
STEREOISOMER_IDS = [9, 17, 27, 29, 33, 34, 35, 46, 51, 79, 119, 120, 127, 130, 149, 153, 164, 174, 181, 182,
                    186, 190, 191, 201, 202, 211, 214, 230, 235, 245, 247, 248, 249, 254, 259, 260, 269, 279,
                    281, 284, 287, 288, 290, 293, 304, 305]
ORDER = CONFORMER_IDS + STEREOISOMER_IDS

TENSOR_COLUMNS = ["XX", "XY", "XZ", "YX", "YY", "YZ", "ZX", "ZY", "ZZ"]
SWEETNESS = "Sweetness (logSw)"
FEATURES = {"Third eigenvalue": "Eigenvalue3", "Trace": "Trace", "Determinant": "Determinant",
            "Anisotropy": "Anisotropy", "Eigenvalue range": "EigenRange",
            "Second eigenvalue": "Eigenvalue2", "First eigenvalue": "Eigenvalue1"}
GROUPS = ["Low", "Medium", "High"]
PAIRS = [("Low", "Medium"), ("Low", "High"), ("Medium", "High")]


def read_polarizability(path):
    """Return the polarizability tensor of the last Polarizability block."""
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    positions = [i for i, line in enumerate(lines) if line.startswith(" Polarizability=")]
    i = positions[-1]
    values = re.findall(r"[-+]?\d*\.\d+D[-+]\d+", lines[i] + " " + lines[i + 1])[:6]
    xx, xy, yy, xz, yz, zz = [float(v.replace("D", "E")) for v in values]
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])


def isotropic_and_anisotropy(tensor):
    e1, e2, e3 = np.sort(np.linalg.eigvalsh(tensor))
    return np.trace(tensor) / 3.0, np.sqrt(0.5 * ((e1 - e2) ** 2 + (e2 - e3) ** 2 + (e3 - e1) ** 2))


def derived_quantities(tensor):
    e1, e2, e3 = np.sort(np.linalg.eigvalsh(tensor))
    return {"Eigenvalue3": e3, "Trace": np.trace(tensor), "EigenRange": e3 - e1,
            "Anisotropy": np.sqrt(0.5 * ((e1 - e2) ** 2 + (e2 - e3) ** 2 + (e3 - e1) ** 2)),
            "Determinant": np.linalg.det(tensor), "Eigenvalue2": e2, "Eigenvalue1": e1}


def tensors_of(frame):
    return {int(row.Order): np.array([row[c] for c in TENSOR_COLUMNS], dtype=float).reshape(3, 3)
            for _, row in frame.iterrows()}


def cliffs_delta(x, y):
    return float(np.sign(np.asarray(x)[:, None] - np.asarray(y)[None, :]).sum() / (len(x) * len(y)))


def analyse(tensors, sweetness, low, high):
    """Spearman coefficients, eta squared values and Cliff's delta values."""
    records = [{"Order": i, **derived_quantities(t)} for i, t in tensors.items()]
    frame = pd.DataFrame(records).merge(sweetness, on="Order")
    y = frame[SWEETNESS]
    groups = pd.cut(y, bins=[y.min() - 0.001, low, high, y.max() + 0.001], labels=GROUPS)
    result = {}
    for label, column in FEATURES.items():
        values = {g: frame.loc[groups == g, column].values for g in GROUPS}
        h = kruskal(*[values[g] for g in GROUPS])[0]
        n = sum(len(v) for v in values.values())
        result[label] = {"rho": spearmanr(frame[column], y)[0],
                         "eta2": (h - len(GROUPS) + 1) / (n - len(GROUPS)),
                         "deltas": {f"{a} vs {b}": cliffs_delta(values[a], values[b]) for a, b in PAIRS}}
    return result


def main():
    dataset = pd.read_csv(DATASET)
    alternative = pd.read_csv(ALTERNATIVE_DATASET)
    # the Molecule column holds the identifier and the name, as "<ID>-<name>"
    names = {int(row.Order): str(row.Molecule).split("-", 1)[1] for _, row in dataset.iterrows()}

    final_tensors = tensors_of(dataset)
    alternative_tensors = tensors_of(alternative)
    pubchem_tensors = {i: read_polarizability(PUBCHEM_OUTPUT_DIR / PUBCHEM_FILES[i]) for i in CONFORMER_IDS}

    # Table S14, one row per compound
    rows = []
    for i in ORDER:
        other = pubchem_tensors[i] if i in pubchem_tensors else alternative_tensors[i]
        iso, aniso = isotropic_and_anisotropy(final_tensors[i])
        iso_other, aniso_other = isotropic_and_anisotropy(other)
        rows.append({
            "ID": i,
            "Compound": names[i] + ("*" if i in STEREOISOMER_IDS else ""),
            "Comparison": "stereoisomer" if i in STEREOISOMER_IDS else "conformer",
            "Isotropic polarizability": iso,
            "Isotropic polarizability, alternative structure": iso_other,
            "Difference (%)": abs(iso_other - iso) / iso * 100,
            "Anisotropy": aniso,
            "Anisotropy, alternative structure": aniso_other,
            "Anisotropy difference (%)": abs(aniso_other - aniso) / aniso * 100,
        })
    table_s14 = pd.DataFrame(rows)
    table_s14.to_csv(HERE / "table_S14_conformer_and_stereoisomer_comparison.csv", index=False)

    # Table S15, the analyses repeated with the alternative structures
    sweetness = dataset[["Order", SWEETNESS]]
    low = round(dataset[SWEETNESS].quantile(1 / 3), 10)
    high = round(dataset[SWEETNESS].quantile(2 / 3), 10)
    base = analyse(final_tensors, sweetness, low, high)
    with_conformers = analyse({**final_tensors, **pubchem_tensors}, sweetness, low, high)
    with_stereoisomers = analyse({**final_tensors, **{i: alternative_tensors[i] for i in STEREOISOMER_IDS}},
                                 sweetness, low, high)

    rows = []
    for star, substituted in ((False, with_conformers), (True, with_stereoisomers)):
        for label in FEATURES:
            b, a = base[label], substituted[label]
            rows.append({
                "Feature": label + ("*" if star else ""),
                "Substitution": "stereoisomer" if star else "conformer",
                "Spearman rho": b["rho"],
                "Spearman rho, substituted": a["rho"],
                "Difference": abs(a["rho"] - b["rho"]),
                "Eta squared": b["eta2"],
                "Eta squared, substituted": a["eta2"],
                "Eta squared difference": abs(a["eta2"] - b["eta2"]),
                "Largest change in Cliff's delta": max(abs(a["deltas"][c] - b["deltas"][c]) for c in a["deltas"]),
            })
    table_s15 = pd.DataFrame(rows)
    table_s15.to_csv(HERE / "table_S15_correlation_changes.csv", index=False)

    for comparison, part in table_s14.groupby("Comparison"):
        print(f"{comparison}: {len(part)} compounds, "
              f"isotropic polarizability {part['Difference (%)'].mean():.2f}%, "
              f"anisotropy {part['Anisotropy difference (%)'].mean():.2f}%")
    for substitution, part in table_s15.groupby("Substitution"):
        worst = part.loc[part["Difference"].idxmax()]
        print(f"{substitution}: largest change in the Spearman coefficient "
              f"{worst['Difference']:.4f} ({worst['Feature']})")


if __name__ == "__main__":
    main()
