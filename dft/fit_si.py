"""Stiffness of the symmetric Si–C stretch, once the constrained scans exist.

Three bonds (or two, at the edge) move together, so the curvature of the
cell energy divided by the number of bonds is the pair stiffness, the same
definition as the primitive-cell C–C curve.
"""

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HA_EV = 27.211386245988


def free_energy(path: Path) -> float:
    data = json.loads(path.read_text())
    if "free_energy" in data and data["free_energy"] is not None:
        return data["free_energy"]
    return data["final"]["free_energy"]


def motif(directory: Path, bonds: int) -> dict | None:
    points = []
    for case in sorted(directory.glob("s_*")):
        result = case / "ursadft_results.json"
        if not result.exists():
            continue
        data = json.loads(result.read_text())
        if not data.get("converged"):
            continue
        scale = float(case.name.split("_")[1])
        points.append((scale, free_energy(result)))
    if len(points) < 5:
        return None
    scale = np.array([p[0] for p in points])
    energy = np.array([p[1] for p in points]) * HA_EV
    # The s=1 geometry is the relaxed one; the bond length is read from the
    # structure the scan was built from, via the printed equilibrium.
    eq = json.loads((directory / "equilibrium.json").read_text())
    r = scale * eq["bond_A"]
    projected = scale * eq["projected_A"]
    per_bond = (energy - energy.min()) / bonds
    centre = r[np.argmin(energy)]
    inner = np.abs(r - centre) <= 0.08
    coeff = np.polyfit(r[inner], per_bond[inner], 2)
    r0 = float(-coeff[1] / (2 * coeff[0]))
    k = float(2 * coeff[0])
    return {
        "scale": scale.tolist(),
        "bond_A": r.tolist(),
        "projected_A": projected.tolist(),
        "free_energy_eV": energy.tolist(),
        "U_eV_per_bond": per_bond.tolist(),
        "r0_A": r0,
        "projected_r0_A": r0 * eq["projected_A"] / eq["bond_A"],
        "k_eV_per_A2": k,
        "bonds_moved_together": bonds,
        "height_A": eq["height_A"],
    }


def main() -> None:
    out = {}
    for name, bonds in (("si3_scan", 3), ("si_edge_scan", 2)):
        fitted = motif(HERE / name, bonds)
        if fitted is None:
            print(name, "not ready")
            continue
        out[name] = fitted
        print(f"{name}: r0 {fitted['r0_A']:.4f} Å  projected {fitted['projected_r0_A']:.4f} Å  "
              f"k {fitted['k_eV_per_A2']:.1f} eV/Å²")
    if out:
        (HERE / "si_curves.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
