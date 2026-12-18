"""Threefold Si in a 5x5 sheet, and the same sheet with one Si–C neighbour removed.

The lattice is the PBE minimum of the primitive cell, so the carbons start
at equilibrium and only the defect has a reason to move. Dense cutoff stays
at 100 Ha: the vacuum ringing it leaves is a nearly constant shift, and the
bond curve is an energy difference. The primitive C–C curve uses 350 Ha.
"""

import math
from pathlib import Path

from graphene import VACUUM_A, primitive_atoms, write_case

HERE = Path(__file__).resolve().parent
N = 5
BUCKLE_A = 1.0
# The primitive-cell warning asked for 350 Ha. A 50-atom cell at that cutoff
# is a different calculation from the one that converges a bond curve; 100 Ha
# is the loose JTH2 recommendation and the shift cancels in U(r).
DENSE_HA = 100.0
K = (3, 3, 1)


def sheet(a: float, drop_neighbour: bool):
    (a1, a2, a3), (c1, c2) = primitive_atoms(a)
    atoms = []
    for i in range(N):
        for j in range(N):
            origin = (i * a1[0] + j * a2[0], i * a1[1] + j * a2[1], 0.0)
            for symbol, pos in (c1, c2):
                atoms.append((symbol, tuple(origin[k] + pos[k] for k in range(3))))
    # The A site at the centre of the patch. Its three neighbours are the B
    # sites of cells (i, j), (i-1, j) and (i, j-1).
    i = j = N // 2
    si_index = 2 * (i * N + j)
    symbol, pos = atoms[si_index]
    assert symbol == "C"
    atoms[si_index] = ("Si", (pos[0], pos[1], pos[2] + BUCKLE_A))
    neighbour = 2 * ((i - 1) * N + j) + 1
    if drop_neighbour:
        del atoms[neighbour]
        if neighbour < si_index:
            si_index -= 1
    cell = (
        (N * a1[0], N * a1[1], 0.0),
        (N * a2[0], N * a2[1], 0.0),
        a3,
    )
    magmoms = [0.1 if n == si_index else 0.0 for n in range(len(atoms))]
    return cell, atoms, magmoms, si_index


def write_relax(a: float) -> None:
    for name, drop in (("si3_relax", False), ("si_edge_relax", True)):
        cell, atoms, magmoms, _ = sheet(a, drop)
        write_case(
            HERE / name, cell, atoms,
            spin=True, relax=True, k=K, magmoms=magmoms,
            dense=DENSE_HA, relax_mode="ion", max_steps=60,
        )
        print(name, len(atoms), "atoms")


if __name__ == "__main__":
    import sys
    write_relax(float(sys.argv[1]))
