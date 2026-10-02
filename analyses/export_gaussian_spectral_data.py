# %%
from pathlib import Path

import numpy as np

GAUSSIAN_DIR = Path("C:/Users/cagla/Desktop/results")
OUTPUT_DIR = Path("C:/Users/cagla/Desktop/extreme_sweet_app/data/experimental_spectral_data")
LASER_NM = 532.0
TEMPERATURE_K = 298.15
PLANCK = 6.62607015e-34
LIGHT_SPEED_CM = 2.99792458e10
BOLTZMANN = 1.380649e-23


# Frequencies, IR intensities and Raman activities (last frequency block)
def read_frequency_block(path):
    blocks, current = [], None
    for line in Path(path).read_text(encoding="latin-1", errors="replace").splitlines():
        if "Harmonic frequencies (cm**-1)" in line:
            current = {"frequency": [], "ir": [], "raman": []}
            blocks.append(current)
        if current is None:
            continue
        if line.startswith(" Frequencies --"):
            current["frequency"].extend(float(x) for x in line.split("--")[1].split())
        elif line.startswith(" IR Inten    --"):
            current["ir"].extend(float(x) for x in line.split("--")[1].split())
        elif line.startswith(" Raman Activ --"):
            current["raman"].extend(float(x) for x in line.split("--")[1].split())
    last = [b for b in blocks if b["frequency"]][-1]
    return np.array(last["frequency"]), np.array(last["ir"]), np.array(last["raman"])


# Raman activity to intensity (532 nm, 298.15 K)
def raman_intensity(frequency, activity, laser_nm=LASER_NM, temperature=TEMPERATURE_K):
    nu0 = 1.0e7 / laser_nm
    boltzmann_factor = 1.0 - np.exp(-PLANCK * LIGHT_SPEED_CM * frequency / (BOLTZMANN * temperature))
    return (nu0 - frequency) ** 4 * activity / (frequency * boltzmann_factor)


# D-tagatose (pyranose): IR and Raman
frequency, ir_intensity, raman_activity = read_frequency_block(GAUSSIAN_DIR / "tagatose.inp.out_173100")
np.savetxt(OUTPUT_DIR / "d-tagatose-ir_dft.txt", np.column_stack([frequency, ir_intensity]), fmt=["%.4f", "%.4f"], delimiter="\t")
np.savetxt(OUTPUT_DIR / "d-tagatose-raman_dft.txt", np.column_stack([frequency, raman_intensity(frequency, raman_activity)]),
           fmt=["%.4f", "%.17g"], delimiter="\t")

# Advantame: Raman
frequency, _, raman_activity = read_frequency_block(GAUSSIAN_DIR / "advantame.inp.out_173090")
np.savetxt(OUTPUT_DIR / "advantame_raman_dft.txt", np.column_stack([frequency, raman_intensity(frequency, raman_activity)]),
           fmt=["%.4f", "%.17g"], delimiter="\t")
