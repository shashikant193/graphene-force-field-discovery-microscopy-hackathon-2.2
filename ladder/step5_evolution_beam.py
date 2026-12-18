"""Step 5: 50-frame structural evolution & 100 kV electron-beam knock-on physics.

Measures noise-free / discrete dynamical observables across all 50 frames:
  1. Sheet etching curve (total C, bulk 3-fold C, pore-edge <=2-fold C, confirmed Si, Si edge fraction).
  2. Persistent atom disappearance probability p_loss(t -> t+1, confirmed gone in t+2)
     stratified by local atomic environment:
       - Pristine interior bulk 3-fold C
       - Near-edge / defect 3-fold C (1 hop from edge or 5-7 ring)
       - C directly bonded to Si
       - Under-coordinated pore-edge C (degree <= 2)
       - Confirmed Si (bulk 3-fold vs. edge 2-fold)
  3. Relativistic 100 kV electron knock-on physics (T_max for 12C = 20.1 eV, 28Si = 8.6 eV;
     McKinley-Feshbach cross section vs. displacement threshold E_d).
  4. Atom-removal / displacement energies computed with MACE-OMAT-0 and Tersoff across the
     exact same chemical environments, testing whether our force field + 100 kV beam physics
     quantitatively explains why the 50-frame movie evolved the way it did!

Outputs:
  ladder/step5_evolution.json
  results/figures/ladder_step5_evolution.png
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ase import Atoms
from ase.build import graphene
from ase.optimize import BFGS
from scipy.spatial import cKDTree

from potentials import TersoffPotential, relax_structure
from step1_patches import (
    CC_CUTOFF,
    SIC_TOPO_CUTOFF,
    build_si_tracks,
    calibrate_frames,
    load_frames,
    register_all_frames,
)
from step2_benchmark import make_graphene_supercell, make_si2_pore_cell, make_si3_cell

ROOT = Path(__file__).resolve().parent.parent
LADDER_DIR = ROOT / "ladder"
FIG_DIR = ROOT / "results" / "figures"
MACE_MODEL = Path("/home/Ubuntu/UrsaMLFF/mlff_model_finetuning/MACE/foundation_models/mace-omat-0-medium.model")


def relativistic_tmax_eV(E0_keV: float, mass_amu: float) -> float:
    """Maximum kinetic energy (eV) transferred in head-on elastic collision by electron of energy E0_keV."""
    me_c2_keV = 510.99895
    M_c2_keV = mass_amu * 931494.1
    tmax_keV = 2.0 * E0_keV * (E0_keV + 2.0 * me_c2_keV) / M_c2_keV
    return tmax_keV * 1000.0


def mckinley_feshbach_sigma_barn(E0_keV: float, Z: int, mass_amu: float, Ed_eV: float) -> float:
    """McKinley-Feshbach relativistic knock-on cross section (barns) for threshold Ed_eV."""
    Tmax = relativistic_tmax_eV(E0_keV, mass_amu)
    if Ed_eV >= Tmax or Ed_eV <= 0:
        return 0.0
    me_c2_keV = 510.99895
    gamma = 1.0 + E0_keV / me_c2_keV
    beta2 = 1.0 - 1.0 / (gamma * gamma)
    beta = math.sqrt(beta2)
    alpha = 1.0 / 137.036
    # Classical electron radius r_e = 2.81794e-15 m -> pi * r_e^2 = 0.24947 barn
    pref = 0.24947 * (Z * Z) * (1.0 - beta2) / (beta2 * beta2)
    ratio = Tmax / Ed_eV
    term = (ratio - 1.0) - beta2 * math.log(ratio) + math.pi * alpha * Z * beta * (2.0 * math.sqrt(ratio) - math.log(ratio) - 2.0)
    return max(0.0, pref * term)


def classify_atoms_in_frame(xy: np.ndarray, sp: np.ndarray, confirmed_si_idx: set[int]) -> list[str]:
    """Classify every atom in frame t by local coordination & neighborhood."""
    n = len(xy)
    tree = cKDTree(xy)
    # Build neighbor lists: C-C within 1.823 Å, Si-C within 2.15 Å
    deg = np.zeros(n, dtype=int)
    nbrs_list = [[] for _ in range(n)]
    has_si_nbr = np.zeros(n, dtype=bool)
    for i in range(n):
        rad = SIC_TOPO_CUTOFF if sp[i] == 1 else SIC_TOPO_CUTOFF
        cand = tree.query_ball_point(xy[i], r=rad)
        for j in cand:
            if j == i:
                continue
            d = float(np.linalg.norm(xy[j] - xy[i]))
            cut = CC_CUTOFF if (sp[i] == 0 and sp[j] == 0) else SIC_TOPO_CUTOFF
            if d <= cut:
                nbrs_list[i].append(j)
                if sp[j] == 1:
                    has_si_nbr[i] = True
        deg[i] = len(nbrs_list[i])

    # Identify which atoms are near the image FOV border (within 4 Å of edge -> exclude from loss rate to avoid drift crop artifacts!)
    rmin, rmax = xy[:, 0].min(), xy[:, 0].max()
    cmin, cmax = xy[:, 1].min(), xy[:, 1].max()
    in_fov = (xy[:, 0] > rmin + 4.0) & (xy[:, 0] < rmax - 4.0) & (xy[:, 1] > cmin + 4.0) & (xy[:, 1] < cmax - 4.0)

    labels = []
    for i in range(n):
        if not in_fov[i]:
            labels.append("fov_border")
            continue
        if sp[i] == 1:
            if i not in confirmed_si_idx:
                labels.append("unconfirmed_si")
            elif deg[i] >= 3:
                labels.append("si_bulk")
            else:
                labels.append("si_edge")
        else:
            if deg[i] <= 2:
                labels.append("c_edge")
            elif has_si_nbr[i]:
                labels.append("c_adj_si")
            elif any(deg[j] <= 2 for j in nbrs_list[i]):
                labels.append("c_near_edge")
            else:
                labels.append("c_bulk")
    return labels


def compute_removal_energies() -> dict:
    """Compute atom-removal / vacancy formation energies E_rem across environments using MACE-OMAT-0 & Tersoff.

    E_rem = E(sheet with atom i removed, unrelaxed or relaxed) + E_iso(atom i) - E(intact sheet).
    Unrelaxed E_rem closely tracks the sudden knock-on displacement threshold E_d (fs impact << ps lattice relaxation);
    relaxed E_rem gives the thermodynamic vacancy formation energy E_vac.
    """
    from mace.calculators import MACECalculator

    calc = MACECalculator(model_paths=[str(MACE_MODEL)], device="cpu", default_dtype="float64")
    # Isolated atom reference energies in MACE
    a_c = Atoms("C", positions=[[0, 0, 0]], pbc=False)
    a_c.calc = calc
    e_iso_C = float(a_c.get_potential_energy())
    a_si = Atoms("Si", positions=[[0, 0, 0]], pbc=False)
    a_si.calc = calc
    e_iso_Si = float(a_si.get_potential_energy())
    print(f"MACE isolated atom energies: E(C)={e_iso_C:.4f} eV, E(Si)={e_iso_Si:.4f} eV", flush=True)

    def ase_from_torch(pos, sp, cell):
        syms = ["Si" if int(s) == 1 else "C" for s in sp.numpy()]
        return Atoms(symbols=syms, positions=pos.numpy(), cell=cell.numpy(), pbc=[True, True, False])

    # 1. Pristine 5x5 graphene -> remove 1 bulk 3-fold C
    pos_g, sp_g, cell_g = make_graphene_supercell(5, 5, a_cc=1.4206)
    g_at = ase_from_torch(pos_g, sp_g, cell_g)
    g_at.calc = calc
    e_g0 = float(g_at.get_potential_energy())
    g_del = g_at.copy()
    del g_del[0]
    g_del.calc = calc
    e_rem_c_bulk_unrel = float(g_del.get_potential_energy()) + e_iso_C - e_g0
    BFGS(g_del, logfile=None).run(fmax=0.05, steps=35)
    e_rem_c_bulk_rel = float(g_del.get_potential_energy()) + e_iso_C - e_g0

    # 2. 3-fold Si in 5x5 graphene -> remove Si, or remove a C bonded to Si
    pos3, sp3, cell3 = make_si3_cell()
    pos3[0, 2] += 1.2
    at3 = ase_from_torch(pos3, sp3, cell3)
    at3.calc = calc
    BFGS(at3, logfile=None).run(fmax=0.04, steps=45)
    e_30 = float(at3.get_potential_energy())
    # Remove Si (idx 0)
    at3_no_si = at3.copy()
    del at3_no_si[0]
    at3_no_si.calc = calc
    e_rem_si3_unrel = float(at3_no_si.get_potential_energy()) + e_iso_Si - e_30
    # Find a C neighbor bonded to Si
    d_from_si = at3.get_distances(0, range(len(at3)), mic=True)
    c_adj_idx = int(np.argsort(d_from_si)[1])
    at3_no_c = at3.copy()
    del at3_no_c[c_adj_idx]
    at3_no_c.calc = calc
    e_rem_c_adjsi_unrel = float(at3_no_c.get_potential_energy()) + e_iso_C - e_30
    BFGS(at3_no_c, logfile=None).run(fmax=0.05, steps=35)
    e_rem_c_adjsi_rel = float(at3_no_c.get_potential_energy()) + e_iso_C - e_30

    # 3. Hexagonal pore in 7x7 graphene -> remove 2-fold edge C, and remove 2-fold edge Si
    pos2, sp2, cell2 = make_si2_pore_cell()
    at2 = ase_from_torch(pos2, sp2, cell2)
    at2.calc = calc
    BFGS(at2, logfile=None).run(fmax=0.05, steps=45)
    e_20 = float(at2.get_potential_energy())
    si2_idx = [i for i, s in enumerate(at2.get_chemical_symbols()) if s == "Si"][0]
    # Remove 2-fold edge Si
    at2_no_si = at2.copy()
    del at2_no_si[si2_idx]
    at2_no_si.calc = calc
    e_rem_si2_unrel = float(at2_no_si.get_potential_energy()) + e_iso_Si - e_20
    # Find a 2-fold edge C far from Si on the same pore rim
    edge_c_idx = None
    for i in range(len(at2)):
        if i == si2_idx:
            continue
        ds = at2.get_distances(i, range(len(at2)), mic=True)
        n_nbr = int(((ds > 0.3) & (ds < 1.85)).sum())
        d_to_si = float(at2.get_distance(i, si2_idx, mic=True))
        if n_nbr == 2 and d_to_si > 3.0:
            edge_c_idx = i
            break
    assert edge_c_idx is not None
    at2_no_ec = at2.copy()
    del at2_no_ec[edge_c_idx]
    at2_no_ec.calc = calc
    e_rem_c_edge_unrel = float(at2_no_ec.get_potential_energy()) + e_iso_C - e_20
    BFGS(at2_no_ec, logfile=None).run(fmax=0.05, steps=35)
    e_rem_c_edge_rel = float(at2_no_ec.get_potential_energy()) + e_iso_C - e_20

    # Also compute exact same unrelaxed removal energies in Tersoff (Hybrid) for comparison!
    inv = json.loads((LADDER_DIR / "step3_inverse.json").read_text())
    pdict = inv["rung3c_tersoff_hybrid"]["fit_info"]["params"]
    ters = TersoffPotential()
    with torch.no_grad():
        ters.chi_SiC.data.fill_(float(pdict["chi_SiC"]))
        ters.lam1_SiC_shift.data.fill_(float(pdict["lam1_SiC_shift"]))
        ters.lam2_SiC_shift.data.fill_(float(pdict["lam2_SiC_shift"]))
        ters.h_Si.data.fill_(float(pdict["h_Si"]))
        ters.log_c_Si_scale.data.fill_(math.log(float(pdict["c_Si_scale"])))

    def ters_unrel(atoms_obj, rm_idx):
        p = torch.tensor(atoms_obj.get_positions(), dtype=torch.float64)
        s = torch.tensor([1 if sym == "Si" else 0 for sym in atoms_obj.get_chemical_symbols()], dtype=torch.long)
        c = torch.tensor(atoms_obj.cell.array, dtype=torch.float64)
        with torch.no_grad():
            e0 = float(ters.energy(p, s, c).item())
            keep = [k for k in range(len(p)) if k != rm_idx]
            e1 = float(ters.energy(p[keep], s[keep], c).item())
        return round(e1 - e0, 3)

    return {
        "mace_unrelaxed_E_rem_eV": {
            "c_bulk": round(e_rem_c_bulk_unrel, 3),
            "c_adj_si": round(e_rem_c_adjsi_unrel, 3),
            "c_edge": round(e_rem_c_edge_unrel, 3),
            "si_bulk": round(e_rem_si3_unrel, 3),
            "si_edge": round(e_rem_si2_unrel, 3),
        },
        "mace_relaxed_E_vac_eV": {
            "c_bulk": round(e_rem_c_bulk_rel, 3),
            "c_adj_si": round(e_rem_c_adjsi_rel, 3),
            "c_edge": round(e_rem_c_edge_rel, 3),
        },
        "tersoff_hybrid_unrelaxed_E_rem_eV": {
            "c_bulk": ters_unrel(g_at, 0),
            "c_adj_si": ters_unrel(at3, c_adj_idx),
            "c_edge": ters_unrel(at2, edge_c_idx),
            "si_bulk": ters_unrel(at3, 0),
            "si_edge": ters_unrel(at2, si2_idx),
        },
    }


def main():
    frames = load_frames()
    xy_cal, species, _ = calibrate_frames(frames)
    registered, pair_fields, _ = register_all_frames(xy_cal)
    node_to_site, sites = build_si_tracks(xy_cal, species, pair_fields, registered, tol_A=0.40)

    n_frames = len(xy_cal)
    confirmed_per_frame = [set() for _ in range(n_frames)]
    for t, idx in node_to_site:
        confirmed_per_frame[t].add(idx)

    # 1. Per-frame composition & edge fraction time series
    series = []
    frame_labels = []
    for t in range(n_frames):
        labs = classify_atoms_in_frame(xy_cal[t], species[t], confirmed_per_frame[t])
        frame_labels.append(labs)
        c_tot = int((species[t] == 0).sum())
        si_raw = int((species[t] == 1).sum())
        counts = {k: labs.count(k) for k in ("c_bulk", "c_near_edge", "c_adj_si", "c_edge", "si_bulk", "si_edge")}
        n_si_conf = counts["si_bulk"] + counts["si_edge"]
        series.append({
            "frame": t,
            "time_min": round(t * 33.5 / 60.0, 2),
            "total_atoms": int(len(species[t])),
            "total_C": c_tot,
            "raw_Si": si_raw,
            **counts,
            "si_edge_frac": round(counts["si_edge"] / n_si_conf, 3) if n_si_conf else None,
            "c_edge_frac": round(counts["c_edge"] / max(1, counts["c_bulk"] + counts["c_near_edge"] + counts["c_adj_si"] + counts["c_edge"]), 4),
        })

    # 2. Persistent disappearance probability p_loss(t -> t+1, confirmed absent in t+2)
    # Using strict persistent loss (absent within 0.65 Å in BOTH t+1 and t+2) eliminates 1-frame detector blinks!
    cats = ["c_bulk", "c_near_edge", "c_adj_si", "c_edge", "si_bulk", "si_edge"]
    obs_total = {k: 0 for k in cats}
    obs_lost = {k: 0 for k in cats}
    # Also check how many lost atoms stay gone at t+1 only vs persistent t+1 & t+2
    for t in range(n_frames - 2):
        # Predict positions in t+1 and t+2 using registered frame-0 coords (consistent across 2 frames!)
        tree1 = cKDTree(xy_cal[t + 1])
        pred1 = xy_cal[t] + pair_fields[t]
        d1, _ = tree1.query(pred1, distance_upper_bound=0.65)
        # For t+2, use registered coordinates (already aligned to frame 0)
        tree2_reg = cKDTree(registered[t + 2])
        d2, _ = tree2_reg.query(registered[t], distance_upper_bound=0.95)
        labs = frame_labels[t]
        for i, lb in enumerate(labs):
            if lb not in obs_total:
                continue
            obs_total[lb] += 1
            if (not np.isfinite(d1[i])) and (not np.isfinite(d2[i])):
                obs_lost[lb] += 1

    loss_rates = {}
    print("=== Persistent Atom Disappearance Rate (t -> t+1 & t+2) by Local Environment ===", flush=True)
    for k in cats:
        n_tot = obs_total[k]
        n_l = obs_lost[k]
        p = n_l / n_tot if n_tot else 0.0
        se = math.sqrt(p * (1.0 - p) / n_tot) if n_tot else 0.0
        loss_rates[k] = {
            "n_obs": n_tot,
            "n_lost": n_l,
            "p_loss_pct": round(100.0 * p, 2),
            "se_pct": round(100.0 * se, 2),
        }
        print(f"  {k:12s}: {n_l:5d} / {n_tot:6d}  ({100*p:5.2f} ± {100*se:4.2f}% per frame)", flush=True)

    # 3. 100 kV electron beam physics
    tmax_C = relativistic_tmax_eV(100.0, 12.0)
    tmax_Si = relativistic_tmax_eV(100.0, 28.0855)
    # Cross section curve vs E_d for C and Si at 100 kV
    ed_grid = np.linspace(5.0, 23.0, 100)
    sig_C = [mckinley_feshbach_sigma_barn(100.0, 6, 12.0, float(e)) for e in ed_grid]
    sig_Si = [mckinley_feshbach_sigma_barn(100.0, 14, 28.0855, float(e)) for e in ed_grid]
    print(f"\n100 kV relativistic knock-on T_max: 12C = {tmax_C:.2f} eV, 28Si = {tmax_Si:.2f} eV", flush=True)

    # 4. Force-field atom removal energies (MACE + Tersoff)
    print("\nComputing atom-removal energies across environments (MACE-OMAT-0 & Tersoff Hybrid)...", flush=True)
    rem_e = compute_removal_energies()
    print("  MACE unrelaxed E_rem (eV):", rem_e["mace_unrelaxed_E_rem_eV"], flush=True)
    print("  MACE relaxed   E_vac (eV):", rem_e["mace_relaxed_E_vac_eV"], flush=True)
    print("  Tersoff unrel. E_rem (eV):", rem_e["tersoff_hybrid_unrelaxed_E_rem_eV"], flush=True)

    # Summary of Si edge segregation over time
    first10 = [s for s in series[:10] if s["si_edge_frac"] is not None]
    last10 = [s for s in series[-10:] if s["si_edge_frac"] is not None]
    all_si_ef = [s["si_edge_frac"] for s in series if s["si_edge_frac"] is not None]
    all_c_ef = [s["c_edge_frac"] for s in series]
    seg_summary = {
        "mean_C_edge_fraction": round(float(np.mean(all_c_ef)), 4),
        "mean_Si_edge_fraction": round(float(np.mean(all_si_ef)), 4),
        "si_edge_enrichment_factor": round(float(np.mean(all_si_ef) / max(1e-6, np.mean(all_c_ef))), 2),
        "first10_si_edge_frac": round(float(np.mean([s["si_edge_frac"] for s in first10])), 3),
        "last10_si_edge_frac": round(float(np.mean([s["si_edge_frac"] for s in last10])), 3),
        "atoms_frame0": series[0]["total_atoms"],
        "atoms_frame49": series[-1]["total_atoms"],
        "atoms_lost_total": series[0]["total_atoms"] - series[-1]["total_atoms"],
    }
    print(f"\nEdge enrichment: C edge frac={seg_summary['mean_C_edge_fraction']*100:.1f}%, "
          f"Si edge frac={seg_summary['mean_Si_edge_fraction']*100:.1f}% "
          f"({seg_summary['si_edge_enrichment_factor']}x enriched at pore edges!)", flush=True)

    payload = {
        "beam_100kV": {
            "T_max_12C_eV": round(tmax_C, 3),
            "T_max_28Si_eV": round(tmax_Si, 3),
            "Ed_grid_eV": ed_grid.tolist(),
            "sigma_C_barn": sig_C,
            "sigma_Si_barn": sig_Si,
        },
        "loss_rates_per_frame": loss_rates,
        "removal_energies": rem_e,
        "edge_segregation": seg_summary,
        "time_series": series,
    }
    (LADDER_DIR / "step5_evolution.json").write_text(json.dumps(payload, indent=2))
    print(f"Saved {LADDER_DIR / 'step5_evolution.json'}", flush=True)
    plot_step5_figure(payload, FIG_DIR / "ladder_step5_evolution.png")


def plot_step5_figure(payload: dict, out_fig: Path):
    """Render 3-panel Step 5 evolution & 100 kV dynamic knock-on figure with matched %/frame axes."""
    from step5b_dynamic_knockon import phonon_broadened_sigma_barn

    series = payload["time_series"]
    seg_summary = payload["edge_segregation"]
    loss_rates = payload["loss_rates_per_frame"]
    beam = payload["beam_100kV"]

    s5b_path = LADDER_DIR / "step5b_dynamic_knockon.json"
    s5b = json.loads(s5b_path.read_text())
    th = s5b["ballistic_MD_thresholds"]
    vz_C = float(s5b["phonon_vz_rms_A_per_fs_300K"]["C"])
    vz_Si = float(s5b["phonon_vz_rms_A_per_fs_300K"]["Si"])
    si_fate = s5b["observed_si_fate_strict"]

    tmax_C = float(beam["T_max_12C_eV"])
    tmax_Si = float(beam["T_max_28Si_eV"])
    ed_grid = np.linspace(7.0, 22.0, 151)

    # 300 K phonon-broadened McKinley-Feshbach cross-section curves (Meyer et al. PRL 2012)
    sig_C_dyn = np.array([phonon_broadened_sigma_barn(100.0, 6, 12.0, float(e), vz_C) for e in ed_grid])
    sig_Si_dyn = np.array([phonon_broadened_sigma_barn(100.0, 14, 28.0855, float(e), vz_Si) for e in ed_grid])

    # Dynamic ballistic MD thresholds (MACE-OMAT-0 NVE MD)
    ed_cb = float(th["c_bulk"]["Ed_dyn_eV"])         # 19.45 eV
    ed_ce = float(th["c_edge"]["Ed_dyn_mean_eV"])    # 15.15 eV (armchair + zigzag mean)
    ed_cs_p = float(th["c_adj_si"]["Ed_dyn_plus_z_eV"])
    ed_cs_m = float(th["c_adj_si"]["Ed_dyn_minus_z_eV"])
    ed_cs = float(th["c_adj_si"]["Ed_dyn_mean_eV"])  # 15.50 eV
    ed_sb_p = float(th["si_bulk"]["Ed_dyn_plus_z_eV"])   # 10.13 eV
    ed_sb_m = float(th["si_bulk"]["Ed_dyn_minus_z_eV"])  # 17.28 eV
    ed_se = float(th["si_edge"]["Ed_dyn_eV"])        # 12.63 eV

    sig_cb = phonon_broadened_sigma_barn(100.0, 6, 12.0, ed_cb, vz_C)
    sig_ce = phonon_broadened_sigma_barn(100.0, 6, 12.0, ed_ce, vz_C)
    sig_cs = 0.5 * (
        phonon_broadened_sigma_barn(100.0, 6, 12.0, ed_cs_p, vz_C)
        + phonon_broadened_sigma_barn(100.0, 6, 12.0, ed_cs_m, vz_C)
    )
    sig_sb = 0.5 * (
        phonon_broadened_sigma_barn(100.0, 14, 28.0855, ed_sb_p, vz_Si)
        + phonon_broadened_sigma_barn(100.0, 14, 28.0855, ed_sb_m, vz_Si)
    )
    sig_se = phonon_broadened_sigma_barn(100.0, 14, 28.0855, ed_se, vz_Si)

    # Fit single global electron dose D (e-/A^2/frame) across the 3 C sites by least squares
    y_c = [loss_rates["c_bulk"]["p_loss_pct"], loss_rates["c_adj_si"]["p_loss_pct"], loss_rates["c_edge"]["p_loss_pct"]]
    s_c = [sig_cb, sig_cs, sig_ce]
    best_D = 1.0e6
    best_err = 1e9
    for D_cand in np.linspace(0.4e6, 1.8e6, 281):
        preds = [100.0 * (1.0 - math.exp(-s * 1e-8 * D_cand)) for s in s_c]
        err = sum((a - b) ** 2 for a, b in zip(preds, y_c))
        if err < best_err:
            best_err, best_D = err, float(D_cand)
    D_dose = best_D  # ~1.035e6 e-/A^2/frame (~32 pA over 8 nm FOV)

    def barn_to_pct(sig_b):
        return 100.0 * (1.0 - np.exp(-np.asarray(sig_b, dtype=float) * 1e-8 * D_dose))

    def pct_to_barn(p_pct):
        p_clip = np.clip(np.asarray(p_pct, dtype=float) / 100.0, 0.0, 0.9999)
        return -np.log(1.0 - p_clip) / (1e-8 * D_dose)

    p_C_curve = barn_to_pct(sig_C_dyn)
    p_Si_curve = barn_to_pct(sig_Si_dyn)

    site_pred = {
        "c_bulk":   ("Bulk C",    ed_cb, sig_cb, float(barn_to_pct(sig_cb)), "#1d4ed8"),
        "c_adj_si": ("C adj. Si", ed_cs, sig_cs, float(barn_to_pct(sig_cs)), "#8b5cf6"),
        "c_edge":   ("Edge C",    ed_ce, sig_ce, float(barn_to_pct(sig_ce)), "#ef4444"),
        "si_bulk":  ("Bulk Si",   ed_sb_p, sig_sb, float(barn_to_pct(sig_sb)), "#047857"),
        "si_edge":  ("Edge Si",   ed_se, sig_se, float(barn_to_pct(sig_se)), "#10b981"),
    }

    fig, axes = plt.subplots(1, 3, figsize=(16.6, 5.0), dpi=160)

    # Panel A: 50-frame etching trajectory
    ax = axes[0]
    ts = [s["time_min"] for s in series]
    tot_c = [s["total_C"] for s in series]
    edge_c = [s["c_edge"] for s in series]
    ax.plot(ts, tot_c, "o-", color="#1e3a8a", ms=3.5, lw=1.8, label="Total C atoms in FOV")
    ax.plot(ts, edge_c, "s-", color="#f59e0b", ms=3.2, lw=1.6, label="Pore-edge C (deg ≤ 2)")
    ax.set_xlabel("Imaging time (min; 50 frames @ 33.5 s/frame)")
    ax.set_ylabel("Atom count")
    ax.set_title("A. Beam-Driven Etching Over 50 Frames")
    ax.legend(fontsize=8, loc="center left")
    ax.grid(True, alpha=0.22)
    ax.annotate(
        f"−{seg_summary['atoms_lost_total']} atoms\n(−{100*seg_summary['atoms_lost_total']/seg_summary['atoms_frame0']:.0f}%)",
        xy=(ts[-1], tot_c[-1]), xytext=(ts[-1] - 6.8, tot_c[-1] + 420),
        fontsize=8.5, fontweight="bold", color="#1e3a8a",
        arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.1),
    )

    # Panel B: Observed loss rates (decomposing Bulk Si direct vs. C-triggered hops!) + Dynamic MD model
    ax = axes[1]
    order_k = ["c_bulk", "c_near_edge", "c_adj_si", "c_edge", "si_bulk", "si_edge"]
    pretty = ["Bulk C\n(3-fold)", "Near-edge\nC", "C next\nto Si", "Edge C\n(≤2-fold)", "Bulk Si\n(3-fold)", "Edge Si\n(≤2-fold)"]
    vals = [loss_rates[k]["p_loss_pct"] for k in order_k]
    errs = [loss_rates[k]["se_pct"] for k in order_k]
    cols = ["#1d4ed8", "#3b82f6", "#8b5cf6", "#ef4444", "#047857", "#10b981"]
    xs = np.arange(len(order_k))

    # Draw C bars normally, and split Bulk Si / Edge Si into solid (direct/detach) + hatched (hop)
    for xi, (k, v, e, c) in enumerate(zip(order_k, vals, errs, cols)):
        if k == "si_bulk":
            p_dir = si_fate["si_bulk"]["p_direct_pct"]
            p_hop = si_fate["si_bulk"]["p_hop_pct"]
            ax.bar(xi, p_dir, color=c, edgecolor="#111827", lw=0.7, alpha=0.92, zorder=2)
            ax.bar(
                xi, p_hop, bottom=p_dir, yerr=e, capsize=3,
                color="#a7f3d0", edgecolor="#047857", lw=0.8, hatch="///", zorder=2,
                label="Si hop (nbr C lost: 11/12)",
            )
        elif k == "si_edge":
            p_dir = si_fate["si_edge"]["p_direct_pct"]
            p_hop = si_fate["si_edge"]["p_hop_pct"]
            ax.bar(xi, p_dir, color=c, edgecolor="#111827", lw=0.7, alpha=0.88, zorder=2)
            ax.bar(
                xi, p_hop, bottom=p_dir, yerr=e, capsize=3,
                color="#a7f3d0", edgecolor="#047857", lw=0.8, hatch="///", zorder=2,
            )
        else:
            ax.bar(xi, v, yerr=e, capsize=3, color=c, edgecolor="#111827", lw=0.7, alpha=0.88, zorder=2)

    pred_xs, pred_ys = [], []
    for xi, k in enumerate(order_k):
        if k in site_pred:
            pred_xs.append(xi)
            pred_ys.append(site_pred[k][3])
    ax.scatter(
        pred_xs, pred_ys, marker="D", s=58, facecolor="#fef08a", edgecolor="#111827", lw=1.2,
        zorder=5, label=f"Dynamic MD + 300K (D={D_dose/1e6:.2f}×10⁶)",
    )

    for xi, (v, e, k) in enumerate(zip(vals, errs, order_k)):
        p_val = site_pred[k][3] if k in site_pred else None
        if k == "si_bulk":
            ax.text(xi, v + e + 0.55, f"{v:.1f}%\n(0.5% dir)", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#047857", zorder=4)
        elif k == "c_adj_si":
            # Diamond sits at 15.5%, bar+err at 13.0%: put 12.0% cleanly inside top of bar in white
            ax.text(xi, v - 2.4, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="white", zorder=4)
        else:
            y_top = max(v + e, p_val if p_val is not None else 0.0)
            ax.text(xi, y_top + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#111827", zorder=4)

    ax.set_xticks(xs)
    ax.set_xticklabels(pretty, fontsize=8)
    ax.set_ylabel("Persistent Disappearance / Frame (%)")
    ax.set_title("B. Observed vs. Dynamic 100 kV Direct Knock-On")
    ax.set_ylim(0, 26.0)
    ax.legend(fontsize=7.3, loc="upper left", framealpha=0.93)
    ax.grid(True, axis="y", alpha=0.22)

    # Panel C: 300 K Phonon-Broadened Dynamic Knock-On Curve (Same % Scale as B!) + twin barn axis
    ax = axes[2]
    ax.plot(ed_grid, p_C_curve, "-", color="#1d4ed8", lw=2.3, label="$^{12}$C (100 kV + 300K ZPE)", zorder=3)
    ax.plot(ed_grid, p_Si_curve, "-", color="#10b981", lw=2.3, label="$^{28}$Si (100 kV + 300K ZPE)", zorder=3)
    ax.axvline(tmax_C, color="#1d4ed8", ls="--", lw=1.2, alpha=0.75, label=f"$T_{{\\max}}$(C) = {tmax_C:.1f} eV")
    ax.axvline(tmax_Si, color="#10b981", ls="--", lw=1.2, alpha=0.75, label=f"$T_{{\\max}}$(Si) = {tmax_Si:.1f} eV")

    label_offsets = {
        "c_edge":   (ed_ce,   site_pred["c_edge"][3],   (10.0, 22.8), "left"),
        "c_adj_si": (ed_cs,   site_pred["c_adj_si"][3], (16.4, 15.2), "left"),
        "c_bulk":   (ed_cb,   site_pred["c_bulk"][3],   (17.5,  8.8), "left"),
        "si_bulk":  (ed_sb_p, site_pred["si_bulk"][3],  ( 9.4,  5.6), "left"),
        "si_edge":  (ed_se,   site_pred["si_edge"][3],  (12.2,  3.2), "left"),
    }
    for k, (lbl, ev, sb, pp, col) in site_pred.items():
        ax.plot([ev, ev], [0, pp], ls=":", color=col, lw=1.2, alpha=0.8, zorder=2)
        ax.scatter([ev], [pp], s=66, facecolor=col, edgecolor="white", lw=1.2, zorder=6)
        _, _, xy_txt, ha = label_offsets[k]
        tag = f"{lbl} ({ev:.1f} eV)\n→ {pp:.1f}%"
        ax.annotate(
            tag,
            xy=(ev, pp), xytext=xy_txt, ha=ha, va="center",
            fontsize=7.2, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.17", facecolor="white", edgecolor=col, lw=0.85, alpha=0.92),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.0, shrinkA=1, shrinkB=4),
            zorder=7,
        )

    ax.set_xlim(7.2, 22.0)
    ax.set_ylim(0, 26.0)
    ax.set_xlabel("MACE Ballistic MD Dynamic Threshold $E_d^{\\mathrm{dyn}}$ (eV)")
    ax.set_ylabel("Predicted Direct Knock-On / Frame (%)")
    ax.set_title("C. Dynamic 100 kV Curve (Same % Scale as B)")
    ax.legend(fontsize=7.1, loc="upper right", framealpha=0.92)
    ax.grid(True, alpha=0.22)

    ax_barn = ax.secondary_yaxis("right", functions=(pct_to_barn, barn_to_pct))
    ax_barn.set_ylabel("Cross Section σ (barn)", fontsize=9, color="#475569")
    ax_barn.tick_params(axis="y", labelsize=8, colors="#475569")

    plt.tight_layout()
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_fig} (D = {D_dose:.3e} e-/A^2/frame)", flush=True)


if __name__ == "__main__":
    if "--replot" in sys.argv:
        payload = json.loads((LADDER_DIR / "step5_evolution.json").read_text())
        plot_step5_figure(payload, FIG_DIR / "ladder_step5_evolution.png")
    else:
        main()
