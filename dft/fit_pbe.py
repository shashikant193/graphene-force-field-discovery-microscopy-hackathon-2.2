"""Stiffness of the PBE silicon scans, set next to the MACE curves and the movie.

U is the free-energy change per bond that was scaled. F = -dU/dr near the
minimum. A class in the movie only counts a neighbour inside 1.823 Å, and the
Si–C histogram is 0.251 Å wide, so the length the movie records is the part of
the equilibrium length that falls inside that shell.
"""

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HA_EV = 27.211386245988
SIGMA = 0.25139177254155354
CUTOFF = 1.8232264150943398
STEM = {"threefold": 1.540, "edge": 1.627, "all": 1.603}


def free_energy(path: Path) -> float:
    data = json.loads(path.read_text())
    if data.get("free_energy") is not None:
        return data["free_energy"]
    return data["final"]["free_energy"]


def censored(mu: float) -> float:
    alpha = (CUTOFF - mu) / SIGMA
    phi = math.exp(-0.5 * alpha * alpha) / math.sqrt(2 * math.pi)
    Phi = 0.5 * (1 + math.erf(alpha / math.sqrt(2)))
    return mu - SIGMA * phi / Phi


def fit_scan(directory: Path, bonds: int):
    eq_path = directory / "equilibrium.json"
    if not eq_path.exists():
        return None
    eq = json.loads(eq_path.read_text())
    rows = []
    for case in sorted(directory.glob("s_*")):
        result = case / "ursadft_results.json"
        if not result.exists():
            continue
        data = json.loads(result.read_text())
        if not data.get("converged"):
            continue
        scale = float(case.name.split("_")[1])
        rows.append((scale * eq["bond_A"], scale * eq["projected_A"], free_energy(result)))
    if len(rows) < 4:
        return None
    r = np.array([row[0] for row in rows])
    projected = np.array([row[1] for row in rows])
    energy = np.array([row[2] for row in rows]) * HA_EV
    per_bond = (energy - energy.min()) / bonds
    star = r[np.argmin(per_bond)]
    inner = np.abs(r - star) <= 0.08
    coeff = np.polyfit(r[inner], per_bond[inner], 2)
    r0 = float(-coeff[1] / (2 * coeff[0]))
    ratio = eq["projected_A"] / eq["bond_A"]
    return {
        "r0_A": r0,
        "projected_r0_A": r0 * ratio,
        "recorded_A": censored(r0 * ratio),
        "k_eV_per_A2": float(2 * coeff[0]),
        "n": len(rows),
        "bond_A": r.tolist(),
        "projected_A": projected.tolist(),
        "U_eV_per_bond": per_bond.tolist(),
    }


def main() -> None:
    out = {}
    for name, bonds in (("si3_scan", 3), ("si_pore_scan", 2)):
        fitted = fit_scan(HERE / name, bonds)
        if fitted is None:
            print(name, "not ready")
            continue
        out[name] = fitted
        print(f"{name}: r0 {fitted['r0_A']:.3f} Å  projected {fitted['projected_r0_A']:.3f} Å  "
              f"recorded {fitted['recorded_A']:.3f} Å  k {fitted['k_eV_per_A2']:.1f} eV/Å²  n={fitted['n']}")
    if out:
        out["stem_A"] = STEM
        out["shell_cutoff_A"] = CUTOFF
        out["histogram_sigma_A"] = SIGMA
        (HERE / "pbe_silicon.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
