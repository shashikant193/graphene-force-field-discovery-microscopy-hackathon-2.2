"""Step 5b: True Dynamic Knock-On Thresholds (E_d^dyn) & Indirect Si-Migration via MACE Ballistic NVE MD.

Computes from first-principles MACE-OMAT-0 ballistic NVE molecular dynamics (head-on vertical impulse):
  1. Dynamic knock-on ejection threshold E_d^dyn for:
       - Bulk C (3-fold interior graphene)
       - C adjacent to 3-fold Si (+z and -z beam directions)
       - Edge C (2-fold pore rim)
       - Bulk Si (3-fold buckled, +z and -z)
       - Edge Si (2-fold pore rim)
  2. Indirect Bulk-Si displacement/migration threshold E_hop when a 100 kV electron hits one of
     the 3 C atoms bonded to Bulk Si (Susi et al., PRL 2014 bond-inversion / vacancy-shift channel).
  3. Phonon + zero-point out-of-plane velocity-broadened McKinley-Feshbach cross section
     (Meyer et al., PRL 2012) at 100 kV, converting cross sections into %/frame loss rates.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ase import Atoms, units
from ase.md.verlet import VelocityVerlet
from ase.optimize import BFGS
from mace.calculators import MACECalculator

LADDER_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LADDER_DIR))
from step5_evolution_beam import (
    MACE_MODEL,
    make_graphene_supercell,
    make_si2_pore_cell,
    make_si3_cell,
    mckinley_feshbach_sigma_barn,
)


def ase_from_torch(pos, sp, cell) -> Atoms:
    syms = ["Si" if int(s) == 1 else "C" for s in sp.numpy()]
    return Atoms(symbols=syms, positions=pos.numpy(), cell=cell.numpy(), pbc=[True, True, False])


def run_ballistic_kick(
    base_atoms: Atoms,
    calc: MACECalculator,
    atom_idx: int,
    energy_eV: float,
    direction: int = +1,
    n_steps: int = 120,
    dt_fs: float = 1.0,
    track_si_idx: int | None = None,
) -> dict:
    """Apply a vertical kinetic-energy kick along direction*z and integrate NVE MD."""
    at = base_atoms.copy()
    at.calc = calc
    masses = at.get_masses()  # amu
    m_i = masses[atom_idx]
    # In ASE units: E_k = 0.5 * m * v^2  =>  v = sqrt(2 * E_k / m)
    v_z = direction * math.sqrt(2.0 * energy_eV / m_i)
    vel = np.zeros((len(at), 3), dtype=float)
    vel[atom_idx, 2] = v_z
    at.set_velocities(vel)

    z0_sheet = float(np.median(at.positions[:, 2]))
    si_xy0 = at.positions[track_si_idx, :2].copy() if track_si_idx is not None else None

    dyn = VelocityVerlet(at, timestep=dt_fs * units.fs)
    ejected = False
    max_dz = 0.0
    max_si_dxy = 0.0
    for step in range(n_steps):
        dyn.run(1)
        dz = abs(float(at.positions[atom_idx, 2]) - z0_sheet)
        if dz > max_dz:
            max_dz = dz
        if track_si_idx is not None:
            dxy = float(np.linalg.norm(at.positions[track_si_idx, :2] - si_xy0))
            if dxy > max_si_dxy:
                max_si_dxy = dxy
        vz_now = float(at.get_velocities()[atom_idx, 2])
        # Clearly escaped beyond interaction cutoff (5.0 A) moving outward
        if dz > 4.8 and (vz_now * direction > 0):
            ejected = True
            # If tracking Si displacement, run 35 more steps to let Si relax into vacancy
            if track_si_idx is not None:
                for _ in range(35):
                    dyn.run(1)
                    dxy = float(np.linalg.norm(at.positions[track_si_idx, :2] - si_xy0))
                    if dxy > max_si_dxy:
                        max_si_dxy = dxy
            break

    final_dz = abs(float(at.positions[atom_idx, 2]) - z0_sheet)
    final_si_dxy = float(np.linalg.norm(at.positions[track_si_idx, :2] - si_xy0)) if track_si_idx is not None else 0.0
    if final_dz > 4.2:
        ejected = True
    return {
        "energy_eV": energy_eV,
        "ejected": ejected,
        "max_dz": round(max_dz, 3),
        "final_dz": round(final_dz, 3),
        "max_si_dxy": round(max_si_dxy, 3),
        "final_si_dxy": round(final_si_dxy, 3),
    }


def binary_search_threshold(
    base_atoms: Atoms,
    calc: MACECalculator,
    atom_idx: int,
    e_lo: float,
    e_hi: float,
    direction: int = +1,
    tol_eV: float = 0.25,
    predicate=lambda res: res["ejected"],
    track_si_idx: int | None = None,
    n_steps: int = 120,
) -> tuple[float, list[dict]]:
    """Bracket and bisect kinetic energy threshold where predicate(res) becomes True."""
    history = []
    # Check bounds first
    res_hi = run_ballistic_kick(base_atoms, calc, atom_idx, e_hi, direction, n_steps=n_steps, track_si_idx=track_si_idx)
    history.append(res_hi)
    if not predicate(res_hi):
        return float("inf"), history

    res_lo = run_ballistic_kick(base_atoms, calc, atom_idx, e_lo, direction, n_steps=n_steps, track_si_idx=track_si_idx)
    history.append(res_lo)
    if predicate(res_lo):
        return e_lo, history

    lo, hi = e_lo, e_hi
    while (hi - lo) > tol_eV:
        mid = 0.5 * (lo + hi)
        res = run_ballistic_kick(base_atoms, calc, atom_idx, mid, direction, n_steps=n_steps, track_si_idx=track_si_idx)
        history.append(res)
        if predicate(res):
            hi = mid
        else:
            lo = mid
    return round(0.5 * (lo + hi), 3), history


def phonon_broadened_sigma_barn(
    e_beam_kV: float,
    Z: int,
    mass_amu: float,
    Ed_eV: float,
    v_rms_A_per_fs: float,
    n_quad: int = 61,
) -> float:
    """McKinley-Feshbach cross section averaged over Gaussian out-of-plane phonon velocity v_z (Meyer et al. PRL 2012).

    For an atom initially moving with velocity v_z along the beam axis, a collision imparting
    static momentum transfer p_el = sqrt(2 m T_static) produces final kinetic energy:
      E_final(T_static, v_z) = (sqrt(T_static) + sign * sqrt(E_z))^2
    Equivalently, ejection (E_final >= Ed) requires:
      T_static >= (max(0, sqrt(Ed) - sqrt(0.5*m)*v_z))^2.
    Averaging sigma(E_eff(v_z)) over the Gaussian velocity distribution N(0, v_rms^2)
    naturally reproduces Meyer et al.'s sub-threshold tail near T_max!
    """
    if Ed_eV <= 0:
        return 0.0
    # Gauss-Hermite quadrature over u = v_z / (sqrt(2) * v_rms)
    xs, ws = np.polynomial.hermite.hermgauss(n_quad)
    # E_z (eV) from v_z (A/fs): 1 amu * (1 A/fs)^2 = 103.6427 eV
    AMU_A2_FS2_TO_EV = 103.64269656
    total = 0.0
    sqrt_Ed = math.sqrt(Ed_eV)
    for x, w in zip(xs, ws):
        vz = math.sqrt(2.0) * v_rms_A_per_fs * float(x)
        # Signed sqrt(E_z) = sign(vz) * sqrt(0.5 * m * vz^2)
        s_ez = math.copysign(math.sqrt(0.5 * mass_amu * (vz * vz) * AMU_A2_FS2_TO_EV), vz)
        eff_root = max(0.1, sqrt_Ed - s_ez)
        ed_eff = eff_root * eff_root
        total += float(w) * mckinley_feshbach_sigma_barn(e_beam_kV, Z, mass_amu, ed_eff)
    return total / math.sqrt(math.pi)


def main():
    t_start = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running MACE ballistic NVE MD on {dev}...", flush=True)
    calc = MACECalculator(model_paths=[str(MACE_MODEL)], device=dev, default_dtype="float32")

    # 1. Prepare relaxed geometries
    pos_g, sp_g, cell_g = make_graphene_supercell(5, 5, a_cc=1.4206)
    at_g = ase_from_torch(pos_g, sp_g, cell_g)
    at_g.calc = calc
    BFGS(at_g, logfile=None).run(fmax=0.02, steps=20)

    pos3, sp3, cell3 = make_si3_cell()
    pos3[0, 2] += 1.25
    at3 = ase_from_torch(pos3, sp3, cell3)
    at3.calc = calc
    BFGS(at3, logfile=None).run(fmax=0.03, steps=45)
    d_from_si = at3.get_distances(0, range(len(at3)), mic=True)
    c_adj_idx = int(np.argsort(d_from_si)[1])
    print(f"3-fold Si z-height above sheet = {at3.positions[0, 2] - np.median(at3.positions[1:, 2]):.3f} A", flush=True)

    pos2, sp2, cell2 = make_si2_pore_cell()
    at2 = ase_from_torch(pos2, sp2, cell2)
    at2.calc = calc
    BFGS(at2, logfile=None).run(fmax=0.04, steps=45)
    si2_idx = [i for i, s in enumerate(at2.get_chemical_symbols()) if s == "Si"][0]
    edge_c_idx = None
    for i in range(len(at2)):
        if i == si2_idx:
            continue
        ds = at2.get_distances(i, range(len(at2)), mic=True)
        n_nbr = int(((ds > 0.3) & (ds < 1.85)).sum())
        if n_nbr == 2 and float(at2.get_distance(i, si2_idx, mic=True)) > 3.0:
            edge_c_idx = i
            break
    assert edge_c_idx is not None

    results = {}

    print("\n1. Bulk C (3-fold graphene) dynamic E_d...", flush=True)
    ed_c_bulk, _ = binary_search_threshold(at_g, calc, 0, 16.0, 25.0, direction=+1, tol_eV=0.25)
    print(f"   E_d^dyn(Bulk C) = {ed_c_bulk:.2f} eV", flush=True)
    results["c_bulk"] = {"Ed_dyn_eV": ed_c_bulk}

    print("\n2. Edge C (2-fold pore rim) dynamic E_d...", flush=True)
    ed_c_edge, _ = binary_search_threshold(at2, calc, edge_c_idx, 10.0, 20.0, direction=+1, tol_eV=0.25)
    print(f"   E_d^dyn(Edge C) = {ed_c_edge:.2f} eV", flush=True)
    results["c_edge"] = {"Ed_dyn_eV": ed_c_edge}

    print("\n3. C adjacent to 3-fold Si: ejection E_d (+z and -z) AND indirect Si migration E_hop...", flush=True)
    ed_cadj_p, _ = binary_search_threshold(at3, calc, c_adj_idx, 11.0, 23.0, direction=+1, tol_eV=0.3, track_si_idx=0)
    ed_cadj_m, _ = binary_search_threshold(at3, calc, c_adj_idx, 11.0, 23.0, direction=-1, tol_eV=0.3, track_si_idx=0)
    print(f"   E_d^dyn(C adj. Si): +z (toward Si side) = {ed_cadj_p:.2f} eV, -z (away) = {ed_cadj_m:.2f} eV", flush=True)
    # Check Si lateral displacement (> 0.65 A!) when kicking C adj. Si in +z or -z!
    ehop_p, hist_p = binary_search_threshold(
        at3, calc, c_adj_idx, 8.0, 21.0, direction=+1, tol_eV=0.35,
        predicate=lambda r: (r["final_si_dxy"] > 0.65) or r["ejected"], track_si_idx=0, n_steps=160,
    )
    ehop_m, hist_m = binary_search_threshold(
        at3, calc, c_adj_idx, 8.0, 21.0, direction=-1, tol_eV=0.35,
        predicate=lambda r: (r["final_si_dxy"] > 0.65) or r["ejected"], track_si_idx=0, n_steps=160,
    )
    print(f"   E_hop(Si shift > 0.65 A via C-kick): +z = {ehop_p:.2f} eV, -z = {ehop_m:.2f} eV", flush=True)
    results["c_adj_si"] = {
        "Ed_dyn_plus_z_eV": ed_cadj_p,
        "Ed_dyn_minus_z_eV": ed_cadj_m,
        "Ed_dyn_mean_eV": round(0.5 * (ed_cadj_p + ed_cadj_m), 3),
        "E_si_hop_plus_z_eV": ehop_p,
        "E_si_hop_minus_z_eV": ehop_m,
    }

    print("\n4. Bulk Si (3-fold buckled) direct dynamic E_d (+z away from sheet, -z through sheet)...", flush=True)
    ed_si3_p, _ = binary_search_threshold(at3, calc, 0, 8.0, 16.0, direction=+1, tol_eV=0.3)
    ed_si3_m, _ = binary_search_threshold(at3, calc, 0, 8.0, 20.0, direction=-1, tol_eV=0.3)
    print(f"   E_d^dyn(Bulk Si): +z = {ed_si3_p:.2f} eV, -z = {ed_si3_m:.2f} eV", flush=True)
    results["si_bulk"] = {"Ed_dyn_plus_z_eV": ed_si3_p, "Ed_dyn_minus_z_eV": ed_si3_m}

    print("\n5. Edge Si (2-fold pore rim) direct dynamic E_d...", flush=True)
    ed_si2, _ = binary_search_threshold(at2, calc, si2_idx, 6.0, 14.0, direction=+1, tol_eV=0.25)
    print(f"   E_d^dyn(Edge Si) = {ed_si2:.2f} eV", flush=True)
    results["si_edge"] = {"Ed_dyn_eV": ed_si2}

    # --- Compute Meyer-et-al. phonon-broadened 100 kV cross sections & compare to Panel B ---
    # Out-of-plane RMS velocity of graphene C at 300 K (Meyer et al. PRL 2012, Debye/DFT ZPE+300K):
    # v_z,rms(C, 300K) ~ 0.0145 A/fs (corresponds to <E_z> = 0.5*m*v^2 ~ 0.13 eV, standard graphene ZPE+thermal!)
    # For heavier Si (28 amu): v_z,rms scales as ~sqrt(m_C/m_Si) * sqrt(omega_Si/omega_C) ~ 0.0075 A/fs
    vz_C = 0.0145
    vz_Si = 0.0075

    s5 = json.loads((LADDER_DIR / "step5_evolution.json").read_text())
    obs = s5["loss_rates_per_frame"]

    sig_c_bulk = phonon_broadened_sigma_barn(100.0, 6, 12.0, ed_c_bulk, vz_C)
    sig_c_edge = phonon_broadened_sigma_barn(100.0, 6, 12.0, ed_c_edge, vz_C)
    # 50/50 average of +z and -z orientations (Si can buckle up or down relative to the beam!)
    sig_c_adjsi = 0.5 * (
        phonon_broadened_sigma_barn(100.0, 6, 12.0, ed_cadj_p, vz_C)
        + phonon_broadened_sigma_barn(100.0, 6, 12.0, ed_cadj_m, vz_C)
    )
    # Indirect Bulk-Si displacement: 3 bonded C neighbors, each can trigger Si shift > 0.65 A at E_hop!
    sig_si_hop_per_c = 0.5 * (
        phonon_broadened_sigma_barn(100.0, 6, 12.0, ehop_p, vz_C)
        + phonon_broadened_sigma_barn(100.0, 6, 12.0, ehop_m, vz_C)
    )
    sig_si_bulk_direct = 0.5 * (
        phonon_broadened_sigma_barn(100.0, 14, 28.0855, ed_si3_p, vz_Si)
        + phonon_broadened_sigma_barn(100.0, 14, 28.0855, ed_si3_m, vz_Si)
    )
    # Total effective cross section for Bulk Si leaving its (x, y) site = direct + 3 * neighbor-C-triggered hop/vacancy
    # (note: when C is ejected or swapped, check whether 100% or partial; start with 3 * sig_si_hop_per_c)
    sig_si_edge = phonon_broadened_sigma_barn(100.0, 14, 28.0855, ed_si2, vz_Si)

    # Anchor single dose D to Edge C observed 19.91%
    D_dyn = -math.log(1.0 - obs["c_edge"]["p_loss_pct"] / 100.0) / (sig_c_edge * 1e-8)
    e_C = 1.602176634e-19
    I_16nm_pA = D_dyn * (160.0 ** 2) * e_C / 33.5 * 1e12
    I_8nm_pA = D_dyn * (80.4 ** 2) * e_C / 33.5 * 1e12

    print(f"\n=== DYNAMIC + PHONON-BROADENED + INDIRECT-HOP MODEL (elapsed {time.time()-t_start:.1f}s) ===", flush=True)
    print(f"Dose D = {D_dyn:.3e} e-/A^2/frame  (I = {I_16nm_pA:.1f} pA over 16nm, {I_8nm_pA:.1f} pA over 8nm)", flush=True)

    summary_rows = [
        ("c_bulk",   sig_c_bulk,                    obs["c_bulk"]["p_loss_pct"],   obs["c_bulk"]["se_pct"]),
        ("c_adj_si", sig_c_adjsi,                   obs["c_adj_si"]["p_loss_pct"], obs["c_adj_si"]["se_pct"]),
        ("c_edge",   sig_c_edge,                    obs["c_edge"]["p_loss_pct"],   obs["c_edge"]["se_pct"]),
        ("si_bulk_direct", sig_si_bulk_direct,      obs["si_bulk"]["p_loss_pct"],  obs["si_bulk"]["se_pct"]),
        ("si_bulk_total(dir+3*hop)", sig_si_bulk_direct + 3.0 * sig_si_hop_per_c, obs["si_bulk"]["p_loss_pct"], obs["si_bulk"]["se_pct"]),
        ("si_edge",  sig_si_edge,                   obs["si_edge"]["p_loss_pct"],  obs["si_edge"]["se_pct"]),
    ]
    for name, sb, p_obs, se in summary_rows:
        p_pred = 100.0 * (1.0 - math.exp(-sb * 1e-8 * D_dyn))
        print(f"  {name:26s}: sigma={sb:6.2f} barn | pred={p_pred:5.2f}% | obs={p_obs:5.2f} +/- {se:.2f}%", flush=True)

    out = {
        "ballistic_MD_thresholds": results,
        "phonon_vz_rms_A_per_fs": {"C": vz_C, "Si": vz_Si},
        "dose_e_per_A2_per_frame": D_dyn,
        "implied_current_pA_16nm": round(I_16nm_pA, 2),
        "implied_current_pA_8nm": round(I_8nm_pA, 2),
        "cross_sections_barn": {
            "c_bulk": round(sig_c_bulk, 3),
            "c_adj_si": round(sig_c_adjsi, 3),
            "c_edge": round(sig_c_edge, 3),
            "si_bulk_direct": round(sig_si_bulk_direct, 3),
            "si_hop_per_neighbor_C": round(sig_si_hop_per_c, 3),
            "si_edge": round(sig_si_edge, 3),
        },
    }
    (LADDER_DIR / "step5b_dynamic_knockon.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved {LADDER_DIR / 'step5b_dynamic_knockon.json'}", flush=True)


if __name__ == "__main__":
    main()
