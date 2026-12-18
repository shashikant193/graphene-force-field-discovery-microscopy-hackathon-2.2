"""Primitive graphene and the cells derived from it.

The C–C curve is a uniform stretch of this two-atom cell: every bond scales
with the lattice, so one energy divided by the three bonds per cell is U(r).
The silicon cells are built from the relaxed sheet afterwards.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

A_START = 2.46  # Å, the experimental lattice constant, the relaxer's start
VACUUM_A = 18.0
# JTH2 table: C and Si both list 25 Ha as the tight wavefunction cutoff.
WAVEFUNCTION_HA = 25.0
# 100 Ha leaves the carbon pseudo-core form factor ringing into the vacuum
# (the solver asks for 350 Ha on a slab). The primitive cell is cheap enough.
DENSE_HA = 350.0

REPO = Path("/home/Ubuntu/Ursa-XAS/UrsaDFT-PW")
BINARY = REPO / "build" / "src" / "ursadft-pw"


def primitive_atoms(a: float, vacuum: float = VACUUM_A):
    """Two carbons. The bond length is a / sqrt(3)."""
    a1 = (a, 0.0, 0.0)
    a2 = (a / 2.0, a * math.sqrt(3.0) / 2.0, 0.0)
    a3 = (0.0, 0.0, vacuum)
    z = vacuum / 2.0
    c2 = ((a1[0] + a2[0]) / 3.0, (a1[1] + a2[1]) / 3.0, z)
    atoms = [("C", (0.0, 0.0, z)), ("C", c2)]
    return (a1, a2, a3), atoms


def write_extxyz(path: Path, cell, atoms, magmoms=None, fixed=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lattice = " ".join(f"{v:.10f}" for vec in cell for v in vec)
    props = "species:S:1:pos:R:3"
    if magmoms is not None:
        props += ":initial_magmoms:R:1"
    if fixed is not None:
        props += ":move_mask:L:3"
    lines = [
        str(len(atoms)),
        f'Lattice="{lattice}" Properties={props} pbc="T T F"',
    ]
    for i, (symbol, pos) in enumerate(atoms):
        row = f"{symbol} {pos[0]:.10f} {pos[1]:.10f} {pos[2]:.10f}"
        if magmoms is not None:
            row += f" {magmoms[i]:.6f}"
        if fixed is not None:
            mask = fixed[i]
            row += " " + " ".join("T" if flag else "F" for flag in mask)
        lines.append(row)
    path.write_text("\n".join(lines) + "\n")


def input_json(*, spin: bool, relax: bool, k: tuple[int, int, int], mode_extra=None, dense: float = DENSE_HA, relax_mode: str = "ion", max_steps: int = 40) -> dict:
    body = {
        "execution": {"calculation_mode": "relax" if relax else "standard"},
        "discretization_parameters": {
            "coordinates_file": "structure.extxyz",
            "wavefunctionKEcutoff": WAVEFUNCTION_HA,
            "denseKEcutoff": dense,
            "exchange_correlation_functional": "GGA-PBE",
            "spin_polarisation": spin,
            "compute_force": True,
            "coulomb_truncation": "2D",
            "verbosity": 1,
        },
        "scf_parameters": {
            "occupations": "smearing",
            "smearing": "mv",
            "smearing_temperature": 300.0,
            "conv_thr": 1e-7,
            "NumberOfSCFIterations": 80,
            "mixing_beta": 0.3,
        },
        "pawdataset_parameters": {"PAWdatasetRepo": "JTH2"},
        "reciprocal_space_sampling": {
            "nkx": k[0], "nky": k[1], "nkz": k[2],
            "use_symmetry": not spin,
        },
    }
    if relax:
        body["relax_parameters"] = {
            "relax_mode": relax_mode,
            "cell_constraint": "in_plane",
            "optimizer": "lbfgs",
            "force_tolerance": 1e-4,
            "stress_tolerance": 1e-6,
            "max_steps": max_steps,
        }
    if mode_extra:
        body.update(mode_extra)
    return body


def write_case(directory: Path, cell, atoms, *, spin: bool, relax: bool, k, magmoms=None, fixed=None, dense: float = DENSE_HA, relax_mode: str = "ion", max_steps: int = 40) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    write_extxyz(directory / "structure.extxyz", cell, atoms, magmoms, fixed)
    body = input_json(spin=spin, relax=relax, k=k, dense=dense, relax_mode=relax_mode, max_steps=max_steps)
    (directory / "input.json").write_text(json.dumps(body, indent=2) + "\n")


def bond_length(a: float) -> float:
    return a / math.sqrt(3.0)
