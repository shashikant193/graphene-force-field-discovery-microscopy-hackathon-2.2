"""Uniform C–C scan of the primitive cell.

Fractional coordinates stay on the honeycomb, so a single point at each
lattice constant is the relaxed energy of that bond length. Three bonds
per cell: U(r) = (E(r) - E(r0)) / 3.
"""

from pathlib import Path

from graphene import bond_length, primitive_atoms, write_case

HERE = Path(__file__).resolve().parent

# The JTH carbon spheres overlap past 5 % below about 1.31 Å and the solver
# refuses that. A uniform stretch does not dissociate one bond, so the curve
# starts on the repulsive wall and stops at 1.68 Å.
BONDS = [
    1.32, 1.34, 1.36, 1.38, 1.40, 1.41, 1.42,
    1.43, 1.44, 1.46, 1.48, 1.52, 1.56, 1.60, 1.68,
]


def case_dir(bond: float) -> Path:
    return HERE / "cc_scan" / f"r_{bond:.3f}"


def main() -> None:
    for bond in BONDS:
        cell, atoms = primitive_atoms(bond * 3 ** 0.5)
        write_case(case_dir(bond), cell, atoms, spin=False, relax=False, k=(12, 12, 1))
        print(f"{bond:.3f}  a={bond * 3 ** 0.5:.5f}  check={bond_length(bond * 3 ** 0.5):.5f}")


if __name__ == "__main__":
    main()
