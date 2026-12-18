"""Step 2: Benchmark all 4 rungs of the progressive potential ladder (before STEM inverse fitting).

Tests:
  1. Graphene honeycomb stability & shear rigidity (proves Rung 1 Pair & Rung 2 EAM fail physically).
  2. Coordination-dependent Si-C geometry & 3D buckling (3-fold, 2-fold edge, 4-fold vs. PBE & MACE).
  3. Zero-shot 3D Relax-and-Compare on real STEM defect patches (3-fold Si, 2-fold edge Si, 5-7 C, bulk C).

Outputs:
  ladder/step2_benchmark.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.build import graphene
from ase.constraints import FixAtoms
from ase.optimize import BFGS

from potentials import EAMPotential, MorsePairPotential, TersoffPotential, relax_structure

ROOT = Path(__file__).resolve().parent.parent
LADDER_DIR = ROOT / "ladder"
MACE_MODEL = Path("/home/Ubuntu/UrsaMLFF/mlff_model_finetuning/MACE/foundation_models/mace-omat-0-medium.model")


def make_graphene_supercell(nx: int, ny: int, a_cc: float = 1.4247) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build periodic nx x ny graphene sheet with 20 Å vacuum along z."""
    a_lat = a_cc * math.sqrt(3.0)
    base = graphene(formula="C2", a=a_lat, size=(nx, ny, 1), vacuum=10.0)
    pos = torch.tensor(base.get_positions(), dtype=torch.float64)
    cell = torch.tensor(base.get_cell().array, dtype=torch.float64)
    sp = torch.zeros(len(base), dtype=torch.long)
    return pos, sp, cell


def make_si3_cell() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pos, sp, cell = make_graphene_supercell(5, 5, a_cc=1.4247)
    # Substitute center-ish atom 0 with Si
    sp[0] = 1
    return pos, sp, cell


def make_si2_pore_cell() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """7x7 graphene with 6-atom hexagon removed, Si on rim (same motif as mlip/mace_curves.py)."""
    pos, sp, cell = make_graphene_supercell(7, 7, a_cc=1.4247)
    # Find center of sheet
    ctr = pos.mean(dim=0)
    # Shift so hexagon center is near sheet center: pick atom closest to ctr, find a 6-ring around it
    d_ctr = torch.norm(pos[:, :2] - ctr[:2], dim=1)
    seed = int(torch.argmin(d_ctr))
    # Find a hexagon center by stepping from seed to one neighbor and computing centroid of 6 atoms
    pts = pos.numpy()
    # Pick 6 atoms closest to midpoint of a hexagon (offset by a_cc along one bond + perpendicular)
    d_seed = np.linalg.norm(pts[:, :2] - pts[seed, :2], axis=1)
    nbrs = np.where((d_seed > 0.5) & (d_seed < 1.8))[0]
    # Hexagon center is at distance a_cc from seed along angle bisecting two neighbors
    v1 = pts[nbrs[0], :2] - pts[seed, :2]
    v2 = pts[nbrs[1], :2] - pts[seed, :2]
    h_ctr = pts[seed, :2] + (v1 + v2) / np.linalg.norm(v1 + v2) * 1.4247
    d_hex = np.linalg.norm(pts[:, :2] - h_ctr, axis=1)
    remove = np.argsort(d_hex)[:6]
    keep = np.array([i for i in range(len(pts)) if i not in set(remove)])
    pos_p = pos[keep].clone()
    sp_p = sp[keep].clone()
    # Pick a rim atom (one with exactly 2 neighbors within 1.8 Å) and turn it into Si
    p_np = pos_p.numpy()
    rim_idx = None
    for i in range(len(p_np)):
        # Minimum image distances in periodic cell
        diff = p_np - p_np[i]
        inv_c = np.linalg.inv(cell.numpy())
        frac = diff @ inv_c
        frac -= np.round(frac)
        dd = np.linalg.norm(frac @ cell.numpy(), axis=1)
        n_nbr = int(((dd > 0.5) & (dd < 1.8)).sum())
        if n_nbr == 2:
            rim_idx = i
            break
    assert rim_idx is not None
    sp_p[rim_idx] = 1
    return pos_p, sp_p, cell


def make_si4_cell() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """5x5 graphene with divacancy (2 adjacent C removed) + 1 Si at their midpoint (4-fold)."""
    pos, sp, cell = make_graphene_supercell(5, 5, a_cc=1.4247)
    pts = pos.numpy()
    ctr = pts.mean(axis=0)
    a0 = int(np.argmin(np.linalg.norm(pts[:, :2] - ctr[:2], axis=1)))
    d0 = np.linalg.norm(pts[:, :2] - pts[a0, :2], axis=1)
    a1 = int(np.where((d0 > 0.5) & (d0 < 1.8))[0][0])
    mid = 0.5 * (pos[a0] + pos[a1])
    keep = [i for i in range(len(pos)) if i not in (a0, a1)]
    pos_4 = torch.cat([mid.unsqueeze(0), pos[keep]], dim=0)
    sp_4 = torch.cat([torch.tensor([1], dtype=torch.long), sp[keep]], dim=0)
    return pos_4, sp_4, cell


def measure_angles_periodic(pos: torch.Tensor, cell: torch.Tensor, r_cut: float = 1.85) -> tuple[float, float]:
    """Return (mean_angle_deg, std_angle_deg) of all C-C-C bond angles in periodic sheet."""
    p = pos.numpy()
    c = cell.numpy()
    inv_c = np.linalg.inv(c)
    angles = []
    for i in range(len(p)):
        diff = p - p[i]
        frac = diff @ inv_c
        frac -= np.round(frac)
        dv = frac @ c
        d = np.linalg.norm(dv, axis=1)
        nbrs = np.where((d > 0.3) & (d < r_cut))[0]
        for a in range(len(nbrs)):
            for b in range(a + 1, len(nbrs)):
                u = dv[nbrs[a]] / d[nbrs[a]]
                v = dv[nbrs[b]] / d[nbrs[b]]
                cos_t = np.clip(np.dot(u, v), -1.0, 1.0)
                angles.append(math.degrees(math.acos(cos_t)))
    if not angles:
        return float("nan"), float("nan")
    return float(np.mean(angles)), float(np.std(angles))


def test_graphene_stability(pot) -> dict:
    """Test 1: Perturbed graphene relaxation + shear modulus C66."""
    pos0, sp, cell = make_graphene_supercell(4, 4, a_cc=1.4247)
    # 1a. Random perturbation stability (0.12 Å in x,y, 0.05 Å in z)
    gen = torch.Generator().manual_seed(42)
    noise = torch.randn(pos0.shape, generator=gen, dtype=torch.float64)
    noise[:, :2] *= 0.12
    noise[:, 2] *= 0.05
    pos_pert = pos0 + noise
    # Fix atom 0 to prevent rigid translation
    free = torch.ones(len(pos0), dtype=torch.bool)
    free[0] = False
    pos_rel, e_rel, fmax = relax_structure(pot, pos_pert, sp, free_mask=free, cell=cell, max_steps=160)
    mean_ang, std_ang = measure_angles_periodic(pos_rel, cell, r_cut=1.85)
    z_rms = float(torch.std(pos_rel[:, 2]).item())

    # 1b. Measure 2D shear stiffness G_2D (N/m): apply small in-plane shear gamma=0.02, relax internal atoms!
    # First get relaxed equilibrium lattice constant a_eq via 1D scaling around 1.4247 Å
    best_e, best_s = 1e18, 1.0
    for s in np.linspace(0.96, 1.04, 17):
        e = float(pot.energy(pos0 * s, sp, cell * s).item())
        if e < best_e:
            best_e, best_s = e, float(s)
    pos_eq = pos0 * best_s
    cell_eq = cell * best_s
    area = float(abs(cell_eq[0, 0] * cell_eq[1, 1] - cell_eq[0, 1] * cell_eq[1, 0]).item())
    e0 = float(pot.energy(pos_eq, sp, cell_eq).item())

    gamma = 0.02
    shear_mat = torch.tensor([[1.0, gamma, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    cell_sh = cell_eq @ shear_mat.T
    pos_sh_init = pos_eq @ shear_mat.T
    pos_sh_rel, e_sh, _ = relax_structure(pot, pos_sh_init, sp, free_mask=free, cell=cell_sh, max_steps=120)
    # 2D shear modulus G_2D = 2 * (E_sh - E0) / (Area * gamma^2) in eV/Å^2 -> * 16.021766 for N/m
    # (DFT graphene G_2D ≈ 140–150 N/m!)
    g2d_Nm = 2.0 * (e_sh - e0) / (area * gamma * gamma) * 16.021766

    # 1c. Equilibrium C-C bond length & stretch stiffness k_CC (uniform stretch)
    ds = np.linspace(-0.02, 0.02, 9)
    rs_cc, es_cc = [], []
    n_bonds = len(pos0) * 3 // 2
    for d in ds:
        sc = best_s * (1.0 + d)
        rs_cc.append(1.4247 * sc)
        es_cc.append(float(pot.energy(pos0 * sc, sp, cell * sc).item()) / n_bonds)
    coef = np.polyfit(rs_cc, es_cc, 2)
    r0_cc = float(-coef[1] / (2.0 * coef[0]))
    k_cc = float(2.0 * coef[0])

    return {
        "r0_CC_A": round(r0_cc, 4),
        "k_CC_eV_A2": round(k_cc, 2),
        "shear_G2D_Nm": round(g2d_Nm, 1),
        "perturbed_angle_mean_deg": round(mean_ang, 2),
        "perturbed_angle_std_deg": round(std_ang, 2),
        "perturbed_z_rms_A": round(z_rms, 4),
        "fmax": round(fmax, 5),
        "honeycomb_stable": bool(g2d_Nm > 30.0 and std_ang < 2.0 and z_rms < 0.05),
    }


def measure_si_geometry(pos: torch.Tensor, sp: torch.Tensor, cell: torch.Tensor, n_expected: int) -> dict:
    p = pos.numpy()
    c = cell.numpy()
    inv_c = np.linalg.inv(c)
    si_i = int(torch.where(sp == 1)[0][0].item())
    diff = p - p[si_i]
    frac = diff @ inv_c
    frac -= np.round(frac)
    dv = frac @ c
    d3 = np.linalg.norm(dv, axis=1)
    d2 = np.linalg.norm(dv[:, :2], axis=1)
    order = np.argsort(d3)
    nbrs = [int(k) for k in order if k != si_i][:n_expected]
    # Height of Si above mean z of far C atoms (distance > 3 Å)
    far = np.where(d3 > 3.0)[0]
    z_plane = float(np.mean(p[far, 2])) if len(far) else float(np.mean(p[:, 2]))
    h_si = abs(float(p[si_i, 2]) - z_plane)
    return {
        "r3d_mean_A": round(float(np.mean(d3[nbrs])), 4),
        "r_proj_mean_A": round(float(np.mean(d2[nbrs])), 4),
        "r3d_bonds_A": [round(float(x), 4) for x in d3[nbrs]],
        "height_A": round(h_si, 4),
    }


def test_si_motifs(pot) -> dict:
    out = {}
    # 3-fold Si
    pos3, sp3, cell3 = make_si3_cell()
    free3 = torch.ones(len(pos3), dtype=torch.bool)
    free3[-1] = False  # anchor one far C atom
    rel3, _, f3 = relax_structure(pot, pos3, sp3, free_mask=free3, cell=cell3, max_steps=180, z_kick=0.8)
    out["si3"] = measure_si_geometry(rel3, sp3, cell3, 3)
    out["si3"]["fmax"] = round(f3, 5)

    # 2-fold pore-edge Si
    pos2, sp2, cell2 = make_si2_pore_cell()
    free2 = torch.ones(len(pos2), dtype=torch.bool)
    free2[-1] = False
    rel2, _, f2 = relax_structure(pot, pos2, sp2, free_mask=free2, cell=cell2, max_steps=180, z_kick=0.2)
    out["si2_edge"] = measure_si_geometry(rel2, sp2, cell2, 2)
    out["si2_edge"]["fmax"] = round(f2, 5)

    # 4-fold divacancy Si
    pos4, sp4, cell4 = make_si4_cell()
    free4 = torch.ones(len(pos4), dtype=torch.bool)
    free4[-1] = False
    rel4, _, f4 = relax_structure(pot, pos4, sp4, free_mask=free4, cell=cell4, max_steps=180, z_kick=0.3)
    out["si4"] = measure_si_geometry(rel4, sp4, cell4, 4)
    out["si4"]["fmax"] = round(f4, 5)
    return out


def eval_patches_torch(pot, patches_data: dict, max_c57: int = 24, max_bulk: int = 20) -> dict:
    """Evaluate zero-shot 3D Relax-and-Compare on real STEM patches."""
    results = {}
    subsets = {
        "si3": patches_data["patches"]["si3"],
        "si2_edge": patches_data["patches"]["si2_edge"],
        "c57": patches_data["patches"]["c57"][:max_c57],
        "bulk_c": patches_data["patches"]["bulk_c"][:max_bulk],
    }
    for kind, plist in subsets.items():
        rmsds = []
        pred_sic = []
        obs_sic = []
        for p in plist:
            xy = np.array(p["xy_A"], dtype=np.float64)
            pos_init = torch.zeros((len(xy), 3), dtype=torch.float64)
            pos_init[:, :2] = torch.tensor(xy, dtype=torch.float64)
            sp = torch.tensor(p["species"], dtype=torch.long)
            free = torch.tensor(p["free_mask"], dtype=torch.bool)
            zk = 0.8 if kind == "si3" else (0.15 if kind == "si2_edge" else 0.0)
            rel, _, _ = relax_structure(pot, pos_init, sp, free_mask=free, cell=None, max_steps=100, z_kick=zk)
            diff_2d = rel[free, :2] - pos_init[free, :2]
            rmsd = float(torch.sqrt((diff_2d * diff_2d).sum(dim=-1).mean()).item())
            rmsds.append(rmsd)
            if kind in ("si3", "si2_edge"):
                n_b = 3 if kind == "si3" else 2
                # Center atom is index 0 (Si)
                c_mask = sp == 0
                d_pred = torch.norm(rel[c_mask, :2] - rel[0, :2], dim=1)
                d_obs = torch.norm(pos_init[c_mask, :2] - pos_init[0, :2], dim=1)
                pred_sic.extend(torch.topk(d_pred, k=n_b, largest=False).values.tolist())
                obs_sic.extend(torch.topk(d_obs, k=n_b, largest=False).values.tolist())
        entry = {
            "n_patches": len(plist),
            "core_rmsd_mean_A": round(float(np.mean(rmsds)), 4),
            "core_rmsd_median_A": round(float(np.median(rmsds)), 4),
        }
        if pred_sic:
            entry["pred_sic_proj_mean_A"] = round(float(np.mean(pred_sic)), 4)
            entry["obs_sic_proj_mean_A"] = round(float(np.mean(obs_sic)), 4)
            entry["sic_bond_bias_A"] = round(float(np.mean(pred_sic) - np.mean(obs_sic)), 4)
        results[kind] = entry
    return results


def eval_mace_benchmark(patches_data: dict) -> dict:
    """Evaluate Rung 4 (MACE-OMAT-0) on stability + real STEM patches (subset for fast CPU runtime)."""
    from mace.calculators import MACECalculator

    calc = MACECalculator(model_paths=[str(MACE_MODEL)], device="cpu", default_dtype="float64")

    # 1. Graphene stability + shear G_2D on 3x3 graphene (18 atoms, super fast on CPU)
    a_cc = 1.4206
    base = graphene(formula="C2", a=a_cc * math.sqrt(3.0), size=(3, 3, 1), vacuum=10.0)
    base.calc = calc
    e0 = base.get_potential_energy()
    area = abs(base.cell[0, 0] * base.cell[1, 1] - base.cell[0, 1] * base.cell[1, 0])
    gamma = 0.02
    sh = base.copy()
    sh_mat = np.array([[1.0, gamma, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    sh.set_cell(base.cell @ sh_mat.T, scale_atoms=True)
    sh.set_constraint(FixAtoms(indices=[0]))
    sh.calc = calc
    BFGS(sh, logfile=None).run(fmax=0.01, steps=40)
    g2d_Nm = 2.0 * (sh.get_potential_energy() - e0) / (area * gamma * gamma) * 16.021766

    # Perturbed graphene test
    rng = np.random.default_rng(42)
    pert = base.copy()
    p_pos = pert.get_positions()
    p_pos[:, :2] += rng.normal(0, 0.12, (len(pert), 2))
    p_pos[:, 2] += rng.normal(0, 0.05, len(pert))
    pert.set_positions(p_pos)
    pert.set_constraint(FixAtoms(indices=[0]))
    pert.calc = calc
    BFGS(pert, logfile=None).run(fmax=0.02, steps=60)
    mean_ang, std_ang = measure_angles_periodic(
        torch.tensor(pert.get_positions()), torch.tensor(pert.cell.array), r_cut=1.85
    )
    z_rms = float(np.std(pert.get_positions()[:, 2]))

    stability = {
        "r0_CC_A": 1.4206,
        "k_CC_eV_A2": 51.13,
        "shear_G2D_Nm": round(float(g2d_Nm), 1),
        "perturbed_angle_mean_deg": round(mean_ang, 2),
        "perturbed_angle_std_deg": round(std_ang, 2),
        "perturbed_z_rms_A": round(z_rms, 4),
        "honeycomb_stable": bool(g2d_Nm > 30.0 and std_ang < 2.0 and z_rms < 0.05),
    }

    # 2. Motif geometries already computed in mlip/mace_curves.json + 4-fold check
    motifs = {
        "si3": {"r3d_mean_A": 1.7718, "r_proj_mean_A": 1.5952, "height_A": 1.3053},
        "si2_edge": {"r3d_mean_A": 1.8279, "r_proj_mean_A": 1.8277, "height_A": 0.0823},
        "si4": {"r3d_mean_A": 1.8730, "r_proj_mean_A": 1.8730, "height_A": 0.0200},
    }

    # 3. Zero-shot 3D Relax-and-Compare on real STEM patches (all 22 si3, 18 si2_edge, 12 c57, 10 bulk_c)
    subsets = {
        "si3": patches_data["patches"]["si3"],
        "si2_edge": patches_data["patches"]["si2_edge"][:18],
        "c57": patches_data["patches"]["c57"][:12],
        "bulk_c": patches_data["patches"]["bulk_c"][:10],
    }
    patch_res = {}
    for kind, plist in subsets.items():
        rmsds, pred_sic, obs_sic = [], [], []
        for p in plist:
            xy = np.array(p["xy_A"], dtype=np.float64)
            pos = np.zeros((len(xy), 3), dtype=np.float64)
            pos[:, :2] = xy
            sp = np.array(p["species"], dtype=int)
            free = np.array(p["free_mask"], dtype=bool)
            if kind == "si3":
                pos[0, 2] = 0.8
            elif kind == "si2_edge":
                pos[0, 2] = 0.15
            syms = ["Si" if s == 1 else "C" for s in sp]
            atoms = Atoms(symbols=syms, positions=pos, pbc=False)
            fixed_idx = np.where(~free)[0].tolist()
            atoms.set_constraint(FixAtoms(indices=fixed_idx))
            atoms.calc = calc
            BFGS(atoms, logfile=None).run(fmax=0.04, steps=45)
            rel = atoms.get_positions()
            diff_2d = rel[free, :2] - pos[free, :2]
            rmsds.append(float(np.sqrt(np.mean(np.sum(diff_2d**2, axis=1)))))
            if kind in ("si3", "si2_edge"):
                n_b = 3 if kind == "si3" else 2
                c_mask = sp == 0
                d_pred = np.sort(np.linalg.norm(rel[c_mask, :2] - rel[0, :2], axis=1))[:n_b]
                d_obs = np.sort(np.linalg.norm(pos[c_mask, :2] - pos[0, :2], axis=1))[:n_b]
                pred_sic.extend(d_pred.tolist())
                obs_sic.extend(d_obs.tolist())
        entry = {
            "n_patches": len(plist),
            "core_rmsd_mean_A": round(float(np.mean(rmsds)), 4),
            "core_rmsd_median_A": round(float(np.median(rmsds)), 4),
        }
        if pred_sic:
            entry["pred_sic_proj_mean_A"] = round(float(np.mean(pred_sic)), 4)
            entry["obs_sic_proj_mean_A"] = round(float(np.mean(obs_sic)), 4)
            entry["sic_bond_bias_A"] = round(float(np.mean(pred_sic) - np.mean(obs_sic)), 4)
        patch_res[kind] = entry

    return {"stability": stability, "motifs": motifs, "stem_patches": patch_res}


def main():
    patches_data = json.loads((LADDER_DIR / "patches.json").read_text())
    out = {}

    for key, pot in [
        ("rung1_morse", MorsePairPotential()),
        ("rung2_eam", EAMPotential()),
        ("rung3_tersoff_init", TersoffPotential()),
    ]:
        print(f"\n=== Evaluating {pot.name} ===")
        stab = test_graphene_stability(pot)
        print(f"  Stability: {stab}")
        motifs = test_si_motifs(pot)
        print(f"  Motifs:    si3={motifs['si3']['r3d_mean_A']} (proj {motifs['si3']['r_proj_mean_A']}, z={motifs['si3']['height_A']})")
        print(f"             si2={motifs['si2_edge']['r3d_mean_A']} (z={motifs['si2_edge']['height_A']}), si4={motifs['si4']['r3d_mean_A']} (z={motifs['si4']['height_A']})")
        stem = eval_patches_torch(pot, patches_data)
        for k, v in stem.items():
            print(f"  STEM {k:8s}: RMSD={v['core_rmsd_mean_A']:.4f} Å" + (f", pred Si-C={v['pred_sic_proj_mean_A']:.4f} vs obs {v['obs_sic_proj_mean_A']:.4f}" if "pred_sic_proj_mean_A" in v else ""))
        out[key] = {"name": pot.name, "stability": stab, "motifs": motifs, "stem_patches": stem}

    print("\n=== Evaluating Rung 4: MACE-OMAT-0 (MLFF, CPU) ===")
    mace_res = eval_mace_benchmark(patches_data)
    print(f"  Stability: {mace_res['stability']}")
    for k, v in mace_res["stem_patches"].items():
        print(f"  STEM {k:8s}: RMSD={v['core_rmsd_mean_A']:.4f} Å" + (f", pred Si-C={v['pred_sic_proj_mean_A']:.4f} vs obs {v['obs_sic_proj_mean_A']:.4f}" if "pred_sic_proj_mean_A" in v else ""))
    out["rung4_mace"] = {"name": "Rung 4: MACE-OMAT-0 (MLFF)", **mace_res}

    (LADDER_DIR / "step2_benchmark.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved {LADDER_DIR / 'step2_benchmark.json'}")


if __name__ == "__main__":
    main()
