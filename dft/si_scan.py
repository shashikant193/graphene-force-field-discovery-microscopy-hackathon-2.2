"""Constrained bond scan on a relaxed silicon cell.

Every Si–C vector is scaled by the same factor, which keeps the buckling
angle, and those atoms are then held fixed while the rest of the sheet
relaxes. The length STEM can see is the in-plane projection.
"""

import json
import math
from pathlib import Path

from graphene import write_case
from silicon import DENSE_HA, K

HERE = Path(__file__).resolve().parent
# 0.92 of the relaxed Si–C bond lands near 1.62 Å, where the Si and C
# compensation spheres can overlap and the solver stops. 0.96 stays clear.
SCALES = [0.96, 0.98, 1.00, 1.02, 1.04, 1.06, 1.10, 1.16, 1.24]


def read_last(path: Path):
    frames = path.read_text().split("\n\n")
    frames = [f for f in frames if f.strip()]
    lines = frames[-1].splitlines()
    n = int(lines[0])
    comment = lines[1]
    lattice = comment.split('Lattice="')[1].split('"')[0].split()
    cell = tuple(tuple(float(x) for x in lattice[3 * i:3 * i + 3]) for i in range(3))
    atoms = []
    for line in lines[2:2 + n]:
        parts = line.split()
        atoms.append((parts[0], tuple(float(x) for x in parts[1:4])))
    return cell, atoms


def silicon_and_neighbours(atoms, count):
    si = [i for i, (s, _) in enumerate(atoms) if s == "Si"]
    if len(si) != 1:
        raise SystemExit(f"expected one Si, found {len(si)}")
    si = si[0]
    origin = atoms[si][1]
    order = sorted(range(len(atoms)), key=lambda i: math.dist(origin, atoms[i][1]) if i != si else 1e9)
    return si, order[:count]


def build(source: Path, destination: Path, neighbours: int) -> None:
    cell, atoms = read_last(source)
    si, bonded = silicon_and_neighbours(atoms, neighbours)
    origin = atoms[si][1]
    vectors = [tuple(atoms[i][1][k] - origin[k] for k in range(3)) for i in bonded]
    lengths = [math.sqrt(sum(v[k] ** 2 for k in range(3))) for v in vectors]
    projected = [math.sqrt(v[0] ** 2 + v[1] ** 2) for v in vectors]
    rest = sorted(math.dist(origin, atoms[i][1]) for i in range(len(atoms)) if i != si and i not in set(bonded))
    if rest and rest[0] < max(lengths) + 0.4:
        raise SystemExit(f"{source.parent.name}: the next atom is {rest[0]:.3f} Å, too close to the bonded shell")
    print(f"{source.parent.name}: 3D {sum(lengths)/len(lengths):.4f} Å  "
          f"projected {sum(projected)/len(projected):.4f} Å  "
          f"height {vectors[0][2]:+.3f} Å")
    for scale in SCALES:
        scaled = []
        for symbol, pos in atoms:
            scaled.append((symbol, pos))
        for index, vector in zip(bonded, vectors):
            scaled[index] = (scaled[index][0], tuple(origin[k] + scale * vector[k] for k in range(3)))
        fixed = []
        held = {si, *bonded}
        for i in range(len(scaled)):
            fixed.append((False, False, False) if i in held else (True, True, True))
        magmoms = [0.1 if i == si else 0.0 for i in range(len(scaled))]
        case = destination / f"s_{scale:.2f}"
        write_case(case, cell, scaled, spin=True, relax=True, k=K, magmoms=magmoms, fixed=fixed, dense=DENSE_HA, relax_mode="ion", max_steps=50)
    carbon_z = [pos[2] for sym, pos in atoms if sym == "C"]
    height = origin[2] - sum(carbon_z) / len(carbon_z)
    (destination / "equilibrium.json").write_text(json.dumps({
        "bond_A": sum(lengths) / len(lengths),
        "projected_A": sum(projected) / len(projected),
        "height_A": height,
    }, indent=2) + "\n")
    print(f"  {len(SCALES)} points in {destination}")


if __name__ == "__main__":
    build(HERE / "si3_relax" / "relaxed.extxyz", HERE / "si3_scan", 3)
    build(HERE / "si_edge_relax" / "relaxed.extxyz", HERE / "si_edge_scan", 2)
