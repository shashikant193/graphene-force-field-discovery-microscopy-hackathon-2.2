"""Si–C and C–C curves from MACE-OMAT-0, checked against the PBE scan.

The foundation model is evaluated on CPU. The C–C curve is the check: the
same uniform stretch already computed with UrsaDFT-PBE. The silicon curves
are the missing piece. U is an energy per bond, zero at the lowest point of
that motif, and F = −dU/dr.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from ase import Atoms, units
from ase.constraints import FixAtoms
from ase.md.langevin import Langevin
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
from ase.optimize import LBFGS
from mace.calculators import MACECalculator

HERE = Path(__file__).resolve().parent
MODEL = "/home/Ubuntu/UrsaMLFF/mlff_model_finetuning/MACE/foundation_models/mace-omat-0-medium.model"
# The PBE numbers this model has to meet before its Si–C curve is worth reporting.
PBE_R0 = 1.4247
PBE_K = 45.97
STEM_THREEFOLD = 1.540
STEM_EDGE = 1.627
STEM_ALL = 1.603
CC_BONDS = [1.32, 1.34, 1.36, 1.38, 1.40, 1.41, 1.42, 1.43, 1.44, 1.46, 1.48, 1.52, 1.56, 1.60, 1.68]
SCALES = [0.94, 0.97, 0.99, 1.00, 1.02, 1.04, 1.08, 1.12, 1.18, 1.26]


def calculator():
    return MACECalculator(model_paths=MODEL, device="cpu", default_dtype="float64")


def primitive(bond: float) -> Atoms:
    a = bond * math.sqrt(3.0)
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([a / 2.0, a * math.sqrt(3.0) / 2.0, 0.0])
    z = 9.0
    basis = np.array([0.0, 0.0, z]), (a1 + a2) / 3.0 + np.array([0.0, 0.0, z])
    return Atoms("CC", positions=basis, cell=[a1, a2, (0, 0, 18.0)], pbc=[True, True, False])


def sheet(a: float, n: int) -> Atoms:
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([a / 2.0, a * math.sqrt(3.0) / 2.0, 0.0])
    z = 9.0
    b2 = (a1 + a2) / 3.0 + np.array([0.0, 0.0, z])
    symbols, positions = [], []
    for i in range(n):
        for j in range(n):
            origin = i * a1 + j * a2
            symbols.append("C")
            positions.append(origin + np.array([0.0, 0.0, z]))
            symbols.append("C")
            positions.append(origin + b2)
    return Atoms(symbols, positions=positions, cell=[n * a1, n * a2, (0, 0, 18.0)], pbc=[True, True, False])


def relax(atoms, calc, fmax=0.03, steps=80):
    atoms.calc = calc
    opt = LBFGS(atoms, logfile=None)
    opt.run(fmax=fmax, steps=steps)
    forces = atoms.get_forces()
    free = np.ones(len(atoms), dtype=bool)
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            free[constraint.index] = False
    peak = float(np.linalg.norm(forces[free], axis=1).max()) if free.any() else 0.0
    return peak


def silicon_geometry(atoms):
    si = next(i for i, s in enumerate(atoms.symbols) if s == "Si")
    d = atoms.get_distances(si, np.arange(len(atoms)), mic=True)
    carbons = [i for i in np.argsort(d) if i != si]
    bonded = carbons[:3]
    lengths = [float(d[i]) for i in bonded]
    vectors = [atoms.get_distance(si, i, mic=True, vector=True) for i in bonded]
    projected = [float(math.hypot(v[0], v[1])) for v in vectors]
    z = atoms.positions[:, 2]
    carbon_mean = float(z[atoms.symbols == "C"].mean())
    return {
        "si": si,
        "bonded": bonded,
        "bond_A": lengths,
        "projected_A": projected,
        "height_A": float(z[si] - carbon_mean),
        "next_A": float(d[carbons[3]]),
    }


def fit_curve(bonds, energy_per_bond):
    r = np.asarray(bonds, float)
    u = np.asarray(energy_per_bond, float)
    u = u - u.min()
    star = r[np.argmin(u)]
    inner = np.abs(r - star) <= 0.06
    if inner.sum() < 4:
        inner = np.ones(len(r), dtype=bool)
    coeff = np.polyfit(r[inner], u[inner], 2)
    r0 = float(-coeff[1] / (2 * coeff[0]))
    k = float(2 * coeff[0])
    # A smooth force from a 4th-order fit of the whole window.
    smooth = np.polyfit(r, u, 4)
    derivative = np.polyder(smooth)
    grid = np.linspace(r.min(), r.max(), 25)
    return {
        "bond_A": r.tolist(),
        "U_eV": u.tolist(),
        "r0_A": r0,
        "k_eV_per_A2": k,
        "F_grid_A": grid.tolist(),
        "F_eV_per_A": (-np.polyval(derivative, grid)).tolist(),
    }


def cc_scan(calc):
    energies = []
    for bond in CC_BONDS:
        atoms = primitive(bond)
        atoms.calc = calc
        energies.append(float(atoms.get_potential_energy()))
    u = (np.array(energies) - min(energies)) / 3.0
    fitted = fit_curve(CC_BONDS, u)
    fitted["raw_eV"] = energies
    return fitted


def substitute(a: float):
    atoms = sheet(a, 5)
    # Centre A site, the same choice as the DFT cell.
    si = 2 * ((5 // 2) * 5 + (5 // 2))
    atoms.symbols[si] = "Si"
    atoms.positions[si, 2] += 1.0
    return atoms


def constrained_scan(relaxed, calc, count):
    ref = silicon_geometry(relaxed)
    bonded = ref["bonded"][:count]
    si = ref["si"]
    origin = relaxed.positions[si].copy()
    vectors = [relaxed.get_distance(si, i, mic=True, vector=True) for i in bonded]
    rows = []
    for scale in SCALES:
        atoms = relaxed.copy()
        for index, vector in zip(bonded, vectors):
            atoms.positions[index] = origin + scale * vector
        held = [si, *bonded]
        atoms.set_constraint(FixAtoms(indices=held))
        peak = relax(atoms, calc, fmax=0.05, steps=60)
        geo = silicon_geometry(atoms)
        rows.append({
            "scale": scale,
            "energy_eV": float(atoms.get_potential_energy()),
            "bond_A": float(np.mean(geo["bond_A"][:count])),
            "projected_A": float(np.mean(geo["projected_A"][:count])),
            "max_force_eV_A": peak,
        })
        print(f"  scale {scale:.2f}  bond {rows[-1]['bond_A']:.3f}  "
              f"proj {rows[-1]['projected_A']:.3f}  Fmax {peak:.3f}", flush=True)
    energy = np.array([row["energy_eV"] for row in rows])
    per_bond = (energy - energy.min()) / count
    fitted = fit_curve([row["bond_A"] for row in rows], per_bond)
    fitted["points"] = rows
    fitted["projected_r0_A"] = fitted["r0_A"] * (ref["projected_A"][0] / ref["bond_A"][0])
    return fitted


def _ring(atoms, start: int):
    """The hexagon reached by always turning left from one bond."""
    nbrs = []
    for i in range(len(atoms)):
        dist = atoms.get_distances(i, np.arange(len(atoms)), mic=True)
        nbrs.append([j for j in range(len(atoms)) if 0 < dist[j] < 1.65])

    def mic(i, j):
        vector = atoms.positions[j] - atoms.positions[i]
        frac = np.linalg.solve(atoms.cell.T, vector)
        frac[:2] -= np.round(frac[:2])
        return atoms.cell.T @ frac

    cur = nbrs[start][0]
    ring = [start, cur]
    prev = start
    while len(ring) < 8:
        incoming = mic(prev, cur)
        score, nxt = -1e9, None
        for cand in nbrs[cur]:
            if cand == prev:
                continue
            outgoing = mic(cur, cand)
            cross = incoming[0] * outgoing[1] - incoming[1] * outgoing[0]
            if cross > score:
                score, nxt = cross, cand
        if nxt == ring[0]:
            break
        ring.append(nxt)
        prev, cur = cur, nxt
    if len(ring) != 6:
        raise RuntimeError(f"expected a hexagon, walked {ring}")
    return ring


def pore(a: float):
    """Silicon substituted for one carbon on the rim of a hexagonal hole.

    Each rim carbon keeps two bonds. The other rim atoms are 2.84 Å away at
    the ideal lattice, far enough that a twofold silicon is at least a
    starting point. The relaxation is allowed to reconstruct it.
    """
    n = 7
    atoms = sheet(a, n)
    start = 2 * ((n // 2) * n + (n // 2))
    removed = set(_ring(atoms, start))
    rim = [i for i in range(len(atoms)) if i not in removed
           and any(atoms.get_distance(i, j, mic=True) < 1.65 for j in removed)]
    si_old = rim[0]
    keep = [i for i in range(len(atoms)) if i not in removed]
    symbols = [("Si" if i == si_old else atoms.symbols[i]) for i in keep]
    positions = atoms.positions[keep].copy()
    positions[keep.index(si_old), 2] += 0.5
    return Atoms(symbols, positions=positions, cell=atoms.cell, pbc=atoms.pbc)


def thermal(atoms, calc):
    sample = atoms.copy()
    sample.calc = calc
    MaxwellBoltzmannDistribution(sample, temperature_K=300, rng=np.random.default_rng(1))
    dyn = Langevin(sample, 1.0 * units.fs, temperature_K=300, friction=0.02, rng=np.random.default_rng(2))
    projected = []
    for step in range(250):
        dyn.run(1)
        if step >= 50 and step % 2 == 0:
            geo = silicon_geometry(sample)
            projected.append(float(np.mean(geo["projected_A"][:3])))
    arr = np.array(projected)
    return {"n": int(arr.size), "mean_A": float(arr.mean()), "std_A": float(arr.std())}


def main():
    calc = calculator()
    print("C–C scan", flush=True)
    cc = cc_scan(calc)
    print(f"MACE r0 {cc['r0_A']:.4f} Å  k {cc['k_eV_per_A2']:.2f} eV/Å²  "
          f"(PBE {PBE_R0:.4f} Å, {PBE_K:.2f})", flush=True)
    a = cc["r0_A"] * math.sqrt(3.0)

    print("threefold relax", flush=True)
    si = substitute(a)
    peak = relax(si, calc, fmax=0.02, steps=100)
    geo = silicon_geometry(si)
    print(f"  bond {np.mean(geo['bond_A']):.3f}  proj {np.mean(geo['projected_A']):.3f}  "
          f"height {geo['height_A']:.3f}  next {geo['next_A']:.3f}  Fmax {peak:.3f}", flush=True)
    print("threefold scan", flush=True)
    si_curve = constrained_scan(si, calc, 3)
    print(f"  r0 {si_curve['r0_A']:.3f}  projected {si_curve['projected_r0_A']:.3f}  "
          f"k {si_curve['k_eV_per_A2']:.1f}", flush=True)

    print("edge pore", flush=True)
    edge = pore(a)
    # Coordination before the relax, so a reconstruction is visible as a change.
    d0 = edge.get_distances(next(i for i, s in enumerate(edge.symbols) if s == "Si"),
                            np.arange(len(edge)), mic=True)
    d0 = np.sort(d0[d0 > 0])
    print(f"  start nearest {d0[:4].round(3).tolist()}  atoms {len(edge)}", flush=True)
    peak_e = relax(edge, calc, fmax=0.03, steps=120)
    edge_geo = silicon_geometry(edge)
    n_bond = sum(1 for x in edge_geo["bond_A"] if x < 2.15)
    print(f"  relaxed nearest {edge_geo['bond_A']}  proj {edge_geo['projected_A']}  "
          f"height {edge_geo['height_A']:.3f}  Fmax {peak_e:.3f}  under 2.15 Å: {n_bond}", flush=True)
    edge_curve = None
    if n_bond == 2 and edge_geo["next_A"] > 2.3:
        print("edge scan", flush=True)
        edge_curve = constrained_scan(edge, calc, 2)
        print(f"  r0 {edge_curve['r0_A']:.3f}  projected {edge_curve['projected_r0_A']:.3f}  "
              f"k {edge_curve['k_eV_per_A2']:.1f}", flush=True)

    print("300 K trajectory", flush=True)
    motion = thermal(si, calc)
    print(f"  projected {motion['mean_A']:.3f} ± {motion['std_A']:.3f} Å", flush=True)

    out = {
        "model": "MACE-OMAT-0-medium",
        "device": "cpu",
        "functional_family": "PBE (OMat24)",
        "cc": cc,
        "pbe_check": {"r0_A": PBE_R0, "k_eV_per_A2": PBE_K},
        "threefold_geometry": {k: geo[k] for k in ("bond_A", "projected_A", "height_A", "next_A")},
        "threefold_relax_force": peak,
        "threefold": si_curve,
        "edge_geometry": {k: edge_geo[k] for k in ("bond_A", "projected_A", "height_A", "next_A")},
        "edge_relax_force": peak_e,
        "edge": edge_curve,
        "thermal_300K": motion,
        "stem": {"threefold_A": STEM_THREEFOLD, "edge_A": STEM_EDGE, "all_A": STEM_ALL},
    }
    path = HERE / "mace_curves.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", path, flush=True)


if __name__ == "__main__":
    main()
