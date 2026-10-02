# %%
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_prominences, savgol_filter

DATA_DIR = Path("C:/Users/cagla/Desktop/extreme_sweet_app/data/experimental_spectral_data")
OUTPUT_DIR = Path("C:/Users/cagla/Desktop/extreme_sweet_app/analyses/spectral_scaling")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Calculated file, experimental file, figure
SPECTRA = {
    ("D-Tagatose", "IR"): ("d-tagatose-ir_dft.txt", "FTIR_ADV_TAG/FTIR_ADV_TAG/TAG.CSV", "S1"),
    ("Advantame", "IR"): ("advantame_ir_dft.txt", "FTIR_ADV_TAG/FTIR_ADV_TAG/ADV.CSV", "S3"),
    ("D-Tagatose", "Raman"): ("d-tagatose-raman_dft.txt", "Raman_ADV_TAG/TAG 50 x 532nm 2400g 50p.txt", "S2"),
    ("Advantame", "Raman"): ("advantame_raman_dft.txt", "Raman_ADV_TAG/ADV 50 x 532nm 2400g 50p.txt", "S4"),
}
CALC_RANGE = {"IR": (400.0, 4000.0), "Raman": (400.0, 3300.0)}
REGIONS = {"Fingerprint": (400.0, 1800.0), "C-H stretch": (2800.0, 3200.0), "O-H and N-H stretch": (3200.0, 4000.0)}
SG_WINDOW, SG_POLY = 21, 3
IR_PROMINENCE, IR_DISTANCE = 0.010, 30
RAMAN_PROMINENCE_FRACTION, RAMAN_DISTANCE = 0.03, 25
MATCH_TOLERANCE = 30
TOLERANCES = [30, 50, 100, np.inf]
BAND_FWHM = 12.0
BAND_GRID_POINTS = 4000
OVERLAY_GRID_POINTS = 5000
CENTROID_BASELINE_PERCENTILE = 5
PEAK_MATCHING = "Peak matching (±30 cm-1)"


# Data loading
def load_calculated(file_name, technique):
    data = np.loadtxt(DATA_DIR / file_name)
    lo, hi = CALC_RANGE[technique]
    mask = (data[:, 0] >= lo) & (data[:, 0] <= hi)
    return data[mask, 0], data[mask, 1]


def load_experimental(file_name, technique):
    if technique == "IR":
        raw = np.loadtxt(DATA_DIR / file_name, delimiter=",")
    else:
        raw = np.loadtxt(DATA_DIR / file_name, comments="#")
    raw = raw[np.argsort(raw[:, 0])]
    if technique == "IR":
        invalid = raw[:, 1] <= 0
        raw = raw[~invalid]
        return raw[:, 0], -np.log10(raw[:, 1] / 100.0), int(invalid.sum())
    return raw[:, 0], raw[:, 1].copy(), 0


# Savitzky-Golay smoothing and peak detection
def detect_peaks(wavenumber, y, technique):
    smoothed = savgol_filter(y, window_length=SG_WINDOW, polyorder=SG_POLY)
    if technique == "IR":
        prominence, distance = IR_PROMINENCE, IR_DISTANCE
    else:
        prominence, distance = RAMAN_PROMINENCE_FRACTION * y.max(), RAMAN_DISTANCE
    index, _ = find_peaks(smoothed, prominence=prominence, distance=distance)
    return index, smoothed


def in_region(x, region):
    lo, hi = REGIONS[region]
    return (x >= lo) & (x <= hi)


# Peak matching by descending calculated intensity
def match_peaks(calc_wn, calc_int, exp_peak_wn, tolerance):
    pairs, used = [], set()
    if len(exp_peak_wn) == 0:
        return pairs
    for i in np.argsort(-calc_int, kind="stable"):
        diffs = np.abs(exp_peak_wn - calc_wn[i])
        j = int(np.argmin(diffs))
        if diffs[j] <= tolerance and j not in used:
            used.add(j)
            pairs.append((float(calc_wn[i]), float(exp_peak_wn[j]), float(calc_int[i])))
    return sorted(pairs, key=lambda p: p[0])


# Scaling factor through the origin
def origin_regression(calc, exp):
    calc, exp = np.asarray(calc), np.asarray(exp)
    factor = float(np.sum(calc * exp) / np.sum(calc ** 2))
    ss_tot = np.sum((exp - exp.mean()) ** 2)
    r2 = float(1 - np.sum((exp - factor * calc) ** 2) / ss_tot) if len(exp) > 1 and ss_tot > 0 else np.nan
    return factor, r2


def lorentzian_curve(grid, centers, heights, fwhm):
    half_width = fwhm / 2.0
    return np.sum(heights[None, :] / (1.0 + ((grid[:, None] - centers[None, :]) / half_width) ** 2), axis=1)


# Band centroid and band maximum
def band_centroid(calc_wn, calc_int, exp_wn, exp_y):
    weights = np.clip(exp_y - np.percentile(exp_y, CENTROID_BASELINE_PERCENTILE), 0, None)
    return float(np.sum(exp_wn * weights) / np.sum(weights)), float(np.sum(calc_wn * calc_int) / np.sum(calc_int))


def band_maximum(calc_wn, calc_int, exp_wn, exp_smoothed, region):
    grid = np.linspace(*REGIONS[region], BAND_GRID_POINTS)
    curve = lorentzian_curve(grid, calc_wn, calc_int, BAND_FWHM)
    k = int(np.argmax(exp_smoothed))
    return float(exp_wn[k]), float(grid[np.argmax(curve)]), k in (0, len(exp_smoothed) - 1)


# Inclusion rules
def inclusion(region, method, at_edge):
    if region == "Fingerprint":
        if method == PEAK_MATCHING:
            return "yes", "Discrete peaks resolvable"
        return "no", "Intensity response not comparable over a wide region"
    if method == PEAK_MATCHING:
        return "no", "Superseded by band measures"
    if at_edge:
        return "no", "Band maximum at region boundary"
    return "yes", "Resolved band"


# Region-resolved analysis and tolerance sensitivity
def analyse(compound, technique, calc_file, exp_file):
    calc_wn, calc_int = load_calculated(calc_file, technique)
    exp_wn, exp_y, n_invalid = load_experimental(exp_file, technique)
    peak_index, exp_smoothed = detect_peaks(exp_wn, exp_y, technique)
    peak_wn = exp_wn[peak_index]
    rows, pairs_all, bands = [], [], {}
    for region in REGIONS:
        mc, me, mp = in_region(calc_wn, region), in_region(exp_wn, region), in_region(peak_wn, region)
        if mc.sum() == 0:
            continue
        pairs = match_peaks(calc_wn[mc], calc_int[mc], peak_wn[mp], MATCH_TOLERANCE)
        pairs_all += [{"Region": region, "calc_wn": c, "exp_wn": e, "calc_int": i, "delta": e - c, "ratio": e / c} for c, e, i in pairs]
        exp_c, calc_c = band_centroid(calc_wn[mc], calc_int[mc], exp_wn[me], exp_y[me])
        exp_m, calc_m, at_edge = band_maximum(calc_wn[mc], calc_int[mc], exp_wn[me], exp_smoothed[me], region)
        bands[region] = {"exp_centroid": exp_c, "calc_centroid": calc_c, "exp_max": exp_m, "calc_max": calc_m, "at_edge": at_edge}
        measures = []
        if len(pairs) > 1:
            factor, r2 = origin_regression([p[0] for p in pairs], [p[1] for p in pairs])
            measures.append((PEAK_MATCHING, len(pairs), factor, r2, np.nan, np.nan))
        measures.append(("Band centroid", int(mc.sum()), exp_c / calc_c, np.nan, exp_c, calc_c))
        measures.append(("Band maximum", int(mc.sum()), exp_m / calc_m, np.nan, exp_m, calc_m))
        for method, n, factor, r2, exp_pos, calc_pos in measures:
            included, reason = inclusion(region, method, at_edge)
            rows.append({"Compound": compound, "Technique": technique, "Region": region, "Method": method, "n": n,
                         "Scaling factor": factor, "R2": r2, "Experimental position (cm-1)": exp_pos,
                         "Calculated position (cm-1)": calc_pos, "Included": included, "Reason": reason})
    fp_calc, fp_peaks = in_region(calc_wn, "Fingerprint"), in_region(peak_wn, "Fingerprint")
    sensitivity = []
    for tolerance in TOLERANCES:
        pairs = match_peaks(calc_wn[fp_calc], calc_int[fp_calc], peak_wn[fp_peaks], tolerance)
        factor, r2 = origin_regression([p[0] for p in pairs], [p[1] for p in pairs])
        sensitivity.append({"Compound": compound, "Technique": technique,
                            "Tolerance": "unrestricted" if np.isinf(tolerance) else f"±{int(tolerance)} cm-1",
                            "n": len(pairs), "Scaling factor": factor, "R2": r2})
    return {"calc_wn": calc_wn, "calc_int": calc_int, "exp_wn": exp_wn, "exp_y": exp_y, "exp_smoothed": exp_smoothed,
            "peak_index": peak_index, "n_invalid": n_invalid, "rows": rows, "sensitivity": sensitivity,
            "pairs": pd.DataFrame(pairs_all), "bands": bands}


results = {key: analyse(*key, calc_file, exp_file) for key, (calc_file, exp_file, _) in SPECTRA.items()}

# Tables S1 and S2

table_s1 = pd.DataFrame([row for r in results.values() for row in r["rows"]])
table_s2 = pd.DataFrame([row for r in results.values() for row in r["sensitivity"]])
table_s1.to_csv(OUTPUT_DIR / "table_S1_region_resolved_scaling_factors.csv", index=False)
table_s2.to_csv(OUTPUT_DIR / "table_S2_matching_tolerance_sensitivity.csv", index=False)
for (compound, technique), r in results.items():
    r["pairs"].to_csv(OUTPUT_DIR / f"matched_pairs_{compound.lower()}_{technique.lower()}.csv", index=False)

pd.set_option("display.width", 250)
print(table_s1.round({"Scaling factor": 4, "R2": 4, "Experimental position (cm-1)": 1, "Calculated position (cm-1)": 1}).to_string(index=False))
print()
print(table_s2.round({"Scaling factor": 4, "R2": 4}).to_string(index=False))


# %%
# Figures S1-S4
C_EXP, C_THEO, C_MATCH, C_GRID = "#1a6faf", "#c0392b", "#d4820a", "#efefef"
REGION_COLOR = {"Fingerprint": C_EXP, "C-H stretch": C_MATCH, "O-H and N-H stretch": C_THEO}
REGION_SHORT = {"Fingerprint": "Fingerprint", "C-H stretch": "C-H", "O-H and N-H stretch": "O-H/N-H"}
REFERENCE_SF = 0.9679
LABELS_PER_REGION = 6

matplotlib.rcParams.update({"font.family": "sans-serif", "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 10.5,
                            "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9, "axes.labelweight": "bold"})


def style_ax(ax, xlabel="Wavenumber (cm⁻¹)", ylabel=None):
    ax.tick_params(which="major", direction="out", length=4, width=0.9, color="#444444")
    ax.minorticks_on()
    ax.tick_params(which="minor", direction="out", length=2, width=0.5, color="#999999")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#888888")
    ax.grid(True, which="major", color=C_GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel, labelpad=4)
    if ylabel:
        ax.set_ylabel(ylabel, labelpad=4)


def info_box(ax, text):
    ax.text(0.005, 0.97, text, transform=ax.transAxes, fontsize=7, color="#333333", va="top",
            bbox=dict(boxstyle="round,pad=0.3", fc="#f8f8f8", ec="#cccccc", lw=0.7))


def draw_figure(compound, technique, figure_id):
    r = results[(compound, technique)]
    rows = table_s1[(table_s1.Compound == compound) & (table_s1.Technique == technique)]
    included = rows[rows.Included == "yes"]
    pairs, bands = r["pairs"], r["bands"]
    exp_norm = r["exp_y"] / r["exp_y"].max()
    peak_wn = r["exp_wn"][r["peak_index"]]
    peak_y = exp_norm[r["peak_index"]]
    prominence = peak_prominences(r["exp_smoothed"], r["peak_index"])[0]
    calc_norm = r["calc_int"] / r["calc_int"].max()
    xlo, xhi = CALC_RANGE[technique]
    grid = np.linspace(xlo, xhi, OVERLAY_GRID_POINTS)
    curve = lorentzian_curve(grid, r["calc_wn"], calc_norm, BAND_FWHM)
    curve = curve / curve.max()
    is_ir = technique == "IR"
    n_modes, n_pairs = len(r["calc_wn"]), len(pairs)
    pct = 100 * n_pairs / n_modes

    fig = plt.figure(figsize=(14, 15), facecolor="white")
    gs = gridspec.GridSpec(4, 1, figure=fig, hspace=0.55, top=0.93, bottom=0.05, left=0.08, right=0.945, height_ratios=[1, 1, 1, 1.1])
    gb = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[3], wspace=0.38, width_ratios=[1.3, 1])
    ax1, ax2, ax3 = (fig.add_subplot(gs[i]) for i in range(3))
    ax4, ax5 = fig.add_subplot(gb[0]), fig.add_subplot(gb[1])

    style_ax(ax1, ylabel="Normalized absorbance" if is_ir else "Normalized Raman intensity")
    ax1.plot(r["exp_wn"], exp_norm, color=C_EXP, lw=1.0, label=f"Experimental {'FTIR' if is_ir else 'Raman'} spectrum")
    for region in REGIONS:
        mask = in_region(peak_wn, region)
        top = np.argsort(-prominence[mask], kind="stable")[:LABELS_PER_REGION]
        col = REGION_COLOR[region]
        ax1.plot(peak_wn[mask][top], peak_y[mask][top], "o", color=col, ms=3.5, zorder=5)
        for w, y in zip(peak_wn[mask][top], peak_y[mask][top]):
            ax1.text(w, y + 0.03, f"{w:.0f}", fontsize=7, color=col, ha="center", rotation=90, va="bottom", fontweight="bold")
    ax1.set_xlim(xlo, xhi)
    ax1.set_ylim(-0.04, 1.6)
    ax1.set_title(f"(a)  Experimental {'FTIR' if is_ir else 'Raman'} Spectrum — {compound}", fontweight="bold", loc="left", pad=5)
    ax1.legend(loc="upper right", bbox_to_anchor=(1.0, 0.85), frameon=True, edgecolor="#bbbbbb")
    if is_ir:
        removed = f"{r['n_invalid']} invalid zero-transmittance point{'s' if r['n_invalid'] != 1 else ''} removed before conversion"
        second = f"Conversion: A = −log₁₀(T/100); {removed}  |  prominence ≥ {IR_PROMINENCE:.3f} A, distance ≥ {IR_DISTANCE} pts"
    else:
        second = f"Intensities as acquired  |  prominence ≥ {RAMAN_PROMINENCE_FRACTION:.0%} of maximum, distance ≥ {RAMAN_DISTANCE} pts"
    info_box(ax1, f"SG smoothing (w = {SG_WINDOW}, p = {SG_POLY}) for peak detection only  |  {len(peak_wn)} peaks detected  |  raw data plotted\n{second}")

    style_ax(ax2, ylabel="Normalized IR intensity" if is_ir else "Normalized Raman intensity")
    ax2.vlines(r["calc_wn"], 0, calc_norm, color=C_THEO, lw=1.5, alpha=0.85,
               label=f"DFT/B3LYP/6-311++G(d,p) calculated {technique} spectrum (unscaled)")
    ax2.set_xlim(xlo, xhi)
    ax2.set_ylim(-0.04, 1.6)
    ax2.set_title(f"(b)  Calculated {technique} Spectrum — DFT/B3LYP/6-311++G(d,p)", fontweight="bold", loc="left", pad=5)
    ax2.legend(loc="upper right", bbox_to_anchor=(1.0, 0.85), frameon=True, edgecolor="#bbbbbb")
    source = ("IR intensities taken directly from the Gaussian output" if is_ir
              else "Raman intensities computed from Gaussian Raman activities for 532 nm excitation at 298.15 K")
    info_box(ax2, f"Gaussian frequency output  |  {n_modes} modes in {xlo:.0f}–{xhi:.0f} cm⁻¹  |  unscaled\n{source}")

    style_ax(ax3, ylabel="Normalized absorbance / intensity")
    ax3.plot(r["exp_wn"], exp_norm, color=C_EXP, lw=1.0, alpha=0.92, label="Experimental (normalized)")
    ax3.plot(grid, curve * 0.80, color=C_THEO, lw=0.9, alpha=0.65,
             label="Calculated (Lorentzian-broadened, FWHM = 12 cm⁻¹, for visual comparison only)")
    for _, p in pairs.iterrows():
        ye = float(np.interp(p.exp_wn, r["exp_wn"], exp_norm))
        ax3.plot([p.exp_wn, p.exp_wn], [ye, -0.04], color=C_MATCH, lw=0.7, alpha=0.45)
        ax3.plot([p.exp_wn, p.calc_wn], [-0.04, -0.04], color=C_MATCH, lw=0.7, alpha=0.45)
        ax3.plot(p.exp_wn, ye, "o", color=C_EXP, ms=4, zorder=6, mew=0.6, mec="white")
        ax3.plot(p.calc_wn, -0.04, "s", color=C_THEO, ms=3.5, zorder=6, mew=0.6, mec="white")
    ax3.axhline(-0.04, color="#cccccc", lw=0.6, ls=":")
    ax3.text(xhi - 50, -0.04, "calc.", color=C_THEO, fontsize=7, va="center", ha="right", fontweight="bold")
    ax3.set_xlim(xlo, xhi)
    ax3.set_ylim(-0.10, 1.35)
    ax3.set_title(f"(c)  Spectral Overlay and Peak Correspondence  |  n = {n_pairs} matched pairs  |  {xlo:.0f}–{xhi:.0f} cm⁻¹  |  "
                  f"{pct:.0f}% of calculated modes matched", fontweight="bold", loc="left", pad=5)
    ax3.legend(loc="upper right", bbox_to_anchor=(1.0, 0.8), frameon=True, edgecolor="#bbbbbb")
    info_box(ax3, "Matching: nearest neighbor within ±30 cm⁻¹ inside each region; priority by descending calculated intensity; "
                  "each experimental peak used once.\n"
                  "Lorentzian broadening for visual comparison only — scale factors derived from discrete peak positions and band positions.")

    style_ax(ax4, xlabel="ν$_{calc}$ (cm$^{-1}$)", ylabel="ν$_{exp}$ − ν$_{calc}$ (cm$^{-1}$)")
    ax4.axhline(0, color="#aaaaaa", lw=1.1, ls="--", zorder=2)
    ax4.axhline(MATCH_TOLERANCE, color="#2ecc71", lw=1.0, ls=":", label="±30 cm⁻¹ matching window")
    ax4.axhline(-MATCH_TOLERANCE, color="#2ecc71", lw=1.0, ls=":")
    sizes = 30 + 140 * pairs.calc_int / pairs.calc_int.max()
    scatter = ax4.scatter(pairs.calc_wn, pairs.delta, s=sizes, c=pairs.calc_int, cmap="YlOrRd", edgecolors="#222222", lw=0.5, zorder=5,
                          label=f"Matched peaks (n = {n_pairs}, size/color ∝ calculated intensity)")
    for region in ["C-H stretch", "O-H and N-H stretch"]:
        if ((included.Region == region) & (included.Method == "Band centroid")).any():
            b = bands[region]
            ax4.scatter([b["calc_centroid"]], [b["exp_centroid"] - b["calc_centroid"]], marker="D", s=110, color=REGION_COLOR[region],
                        edgecolors="#222222", lw=0.8, zorder=6, label=f"{region} band centroid")
    colorbar = plt.colorbar(scatter, ax=ax4, pad=0.01, shrink=0.8)
    colorbar.set_label("Calculated\nintensity (km/mol)" if is_ir else "Calculated\nintensity (arb. units)", fontsize=8)
    colorbar.ax.tick_params(labelsize=7.5)
    ax4.set_xlim(xlo - 20, xhi)
    ax4.set_title("(d)  Deviation of Matched and Band Positions", fontweight="bold", loc="left", pad=5)
    ax4.legend(loc="lower left", frameon=True, edgecolor="#bbbbbb", fontsize=8)

    style_ax(ax5, xlabel="Spectral region", ylabel="ν$_{exp}$ / ν$_{calc}$")
    regions_shown = [region for region in REGIONS if (included.Region == region).any()]
    ax5.axhline(1.0, color="#999999", lw=0.8, zorder=1)
    ax5.axhline(REFERENCE_SF, color="#d62728", lw=1.4, ls="--", label=f"Reference scale factor = {REFERENCE_SF}")
    summary_lines = []
    for x, region in enumerate(regions_shown):
        rr = included[included.Region == region]
        col = REGION_COLOR[region]
        for method, marker in [(PEAK_MATCHING, "o"), ("Band centroid", "s"), ("Band maximum", "^")]:
            value = rr[rr.Method == method]["Scaling factor"]
            if len(value):
                ax5.plot(x, float(value.iloc[0]), marker, color=col if marker != "o" else C_EXP, ms=10, mec="#333333", mew=0.6, zorder=5)
        values = rr["Scaling factor"].values
        summary_lines.append(f"{REGION_SHORT[region]:<12}{values.min():.6f}" + (f" – {values.max():.6f}" if len(values) > 1 else ""))
    for marker, label in [("o", "Discrete peak matching"), ("s", "Band centroid"), ("^", "Band maximum")]:
        ax5.plot([], [], marker, color="#777777", ms=9, label=label)
    ax5.set_xticks(range(len(regions_shown)))
    ax5.set_xticklabels([REGION_SHORT[region] for region in regions_shown])
    ax5.set_xlim(-0.5, len(regions_shown) - 0.5)
    ax5.minorticks_off()
    ax5.text(0.02, 0.03, "\n".join(summary_lines), transform=ax5.transAxes, fontsize=8.5, family="monospace", va="bottom",
             bbox=dict(boxstyle="round,pad=0.45", fc="#f0f4ff", ec="#9999cc", lw=0.8))
    ax5.set_title("(e)  Region-Resolved Scale Factors and Band-Position Ratios", fontweight="bold", loc="left", pad=5)
    ax5.legend(loc="upper right", frameon=True, edgecolor="#bbbbbb", fontsize=8)

    fig.suptitle(f"{compound}: Validation of DFT/B3LYP/6-311++G(d,p) Calculated {technique} Spectrum\n"
                 f"against Experimental {'FTIR' if is_ir else 'Raman'} Data — Region-Resolved Vibrational Frequency Scaling Factor Analysis",
                 fontsize=13, fontweight="bold", y=0.985)
    fig.text(0.5, 0.012, f"Peak matching: automatic, ±30 cm⁻¹ tolerance within each region, {n_pairs} pairs ({pct:.0f}% of {n_modes} calculated modes, "
                         f"{xlo:.0f}–{xhi:.0f} cm⁻¹).  SG smoothing applied to peak detection only; raw experimental data plotted.  "
                         "Lorentzian broadening (FWHM = 12 cm⁻¹) for visual comparison only.",
             ha="center", fontsize=6.8, color="#444444", style="italic")
    output = OUTPUT_DIR / f"Figure_{figure_id}_{compound.lower()}_{technique.lower()}.png"
    fig.savefig(output, dpi=300, facecolor="white")
    plt.close(fig)
    print(output)


for (compound, technique), (_, _, figure_id) in SPECTRA.items():
    draw_figure(compound, technique, figure_id)
