"""r0 and the bond stiffness from the primitive-cell scan.

U is the free energy per bond, zero at the minimum. The stiffness is the
second derivative there, in eV/Å², which is the number the histogram
inversion was compared with.
"""

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HA_EV = 27.211386245988


def collect():
    rows = []
    for path in sorted((HERE / "cc_scan").glob("r_*/ursadft_results.json")):
        bond = float(path.parent.name.split("_")[1])
        data = json.loads(path.read_text())
        if not data.get("converged"):
            raise SystemExit(f"{path.parent.name} did not converge")
        rows.append((bond, data["free_energy"]))
    rows.sort()
    return np.array(rows)


def main() -> None:
    rows = collect()
    r, e_ha = rows[:, 0], rows[:, 1]
    e = e_ha * HA_EV
    # Three bonds in the primitive cell.
    u = (e - e.min()) / 3.0
    # Local quadratic on the points within 0.05 Å of the lowest sample.
    r_star = r[np.argmin(e)]
    inner = np.abs(r - r_star) <= 0.05
    coeff = np.polyfit(r[inner], u[inner], 2)
    r0 = -coeff[1] / (2 * coeff[0])
    k = 2 * coeff[0]
    # Morse on the whole window: D (1 - exp(-a (r-r0)))^2, per bond.
    def morse(x, depth, width, centre):
        return depth * (1 - np.exp(-width * (x - centre))) ** 2

    from scipy.optimize import curve_fit
    guess = (u.max(), 2.0, r0)
    fit, cov = curve_fit(morse, r, u, p0=guess, maxfev=20000)
    k_morse = 2 * fit[0] * fit[1] ** 2
    print(f"points {len(r)}  window {r[0]:.3f}–{r[-1]:.3f} Å")
    print(f"lowest sample {r_star:.3f} Å   cell free energy {e.min():.4f} eV")
    print(f"quadratic r0 {r0:.4f} Å   k {k:.2f} eV/Å²   (points within 0.05 Å)")
    print(f"Morse     r0 {fit[2]:.4f} Å   k {k_morse:.2f} eV/Å²   D {fit[0]:.3f} eV/bond")
    print(f"Morse parameter uncertainties {np.sqrt(np.diag(cov))}")
    out = {
        "bond_A": r.tolist(),
        "free_energy_Ha": e_ha.tolist(),
        "U_eV_per_bond": u.tolist(),
        "quadratic": {"r0_A": r0, "k_eV_per_A2": k, "window_A": 0.05},
        "morse": {
            "r0_A": fit[2], "k_eV_per_A2": k_morse,
            "depth_eV_per_bond": fit[0], "width_per_A": fit[1],
        },
        "functional": "PBE", "dispersion": None, "spin": False,
        "cutoff_Ha": 25, "dense_cutoff_Ha": 350, "kpoints": [12, 12, 1],
    }
    (HERE / "cc_scan" / "curve.json").write_text(json.dumps(out, indent=2) + "\n")
    print("wrote cc_scan/curve.json")


if __name__ == "__main__":
    main()
