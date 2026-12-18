"""Silicon on the rim of a hexagonal hole, in the PBE graphene lattice.

The earlier edge cell deleted one neighbour of a substitutional silicon and
reconstructed into flat fourfold silicon. This cell removes a whole hexagon
and puts silicon on the rim, so it starts with two carbon neighbours.
"""

import math
from pathlib import Path

import numpy as np
from ase import Atoms

from graphene import write_case

HERE = Path(__file__).resolve().parent
# The relaxed primitive lattice of the C–C scan, read off the 5×5 cell.
A = 12.3383889973 / 5.0
N = 6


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
    return Atoms(symbols, positions=positions, cell=[n * a1, n * a2, (0.0, 0.0, 18.0)], pbc=[True, True, False])


def ring(atoms: Atoms, start: int):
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
    walked = [start, cur]
    prev = start
    while len(walked) < 8:
        incoming = mic(prev, cur)
        score, nxt = -1e9, None
        for cand in nbrs[cur]:
            if cand == prev:
                continue
            outgoing = mic(cur, cand)
            cross = incoming[0] * outgoing[1] - incoming[1] * outgoing[0]
            if cross > score:
                score, nxt = cross, cand
        if nxt == walked[0]:
            break
        walked.append(nxt)
        prev, cur = cur, nxt
    if len(walked) != 6:
        raise RuntimeError(f"expected a hexagon, walked {walked}")
    return walked


def build_relax() -> None:
    atoms = sheet(A, N)
    start = 2 * ((N // 2) * N + (N // 2))
    removed = set(ring(atoms, start))
    rim = [i for i in range(len(atoms)) if i not in removed
           and any(atoms.get_distance(i, j, mic=True) < 1.65 for j in removed)]
    si_old = rim[0]
    keep = [i for i in range(len(atoms)) if i not in removed]
    symbols = [("Si" if i == si_old else atoms.symbols[i]) for i in keep]
    positions = atoms.positions[keep].copy()
    positions[keep.index(si_old), 2] += 0.5
    out = Atoms(symbols, positions=positions, cell=atoms.cell, pbc=atoms.pbc)
    si = keep.index(si_old)
    dist = np.sort(out.get_distances(si, np.arange(len(out)), mic=True))
    dist = dist[dist > 0]
    print(f"pore atoms {len(out)}  nearest {dist[:4].round(3).tolist()}")
    cell = tuple(tuple(float(x) for x in vec) for vec in out.cell)
    species = [(sym, tuple(float(x) for x in pos)) for sym, pos in zip(out.symbols, out.positions)]
    magmoms = [0.1 if i == si else 0.0 for i in range(len(out))]
    # 6×6 of the primitive 12×12 mesh is a 2×2 grid.
    write_case(
        HERE / "si_pore_relax", cell, species,
        spin=True, relax=True, k=(2, 2, 1), magmoms=magmoms,
        dense=100.0, relax_mode="ion", max_steps=80,
    )


if __name__ == "__main__":
    build_relax()
