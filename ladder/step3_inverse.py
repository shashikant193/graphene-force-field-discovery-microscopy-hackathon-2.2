"""Step 3: Inverse adjustment of the progressive potential ladder against static STEM frames.

Tests the core expressiveness vs. data-identifiability tradeoff on a leak-free
physical-site train/test split of real STEM defect patches:

  - Rung 1 (Pair Morse): 2 Si-C params fitted via 3D Relax-and-Compare
      -> Easy to fit, stays structurally unphysical (G_2D ~ 0.4 N/m, high test RMSD).
  - Rung 3a (Tersoff init): Literature/DFT-anchored directional bond-order potential.
  - Rung 3b (Tersoff STEM-only): 5 Si-C/angle params fitted purely to STEM train patches.
  - Rung 3c (Tersoff Hybrid STEM+DFT): Same 5 params with a weak 3D DFT physical anchor.
  - Rung 4 (MACE-OMAT-0 MLFF, 9.06M params): Stress test fine-tuning just the 2,192 readout
      weights via static-equilibrium force matching (F_xy -> 0) on the STEM train patches,
      tracking train loss vs. held-out STEM RMSD and PBE DFT physical fidelity.

Outputs:
  ladder/step3_inverse.json
"""

from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.build import graphene
from ase.constraints import FixAtoms
from ase.optimize import BFGS
from scipy.optimize import minimize

from potentials import MorsePairPotential, TersoffPotential, relax_structure
from step2_benchmark import make_graphene_supercell, make_si2_pore_cell, make_si3_cell, measure_si_geometry

ROOT = Path(__file__).resolve().parent.parent
LADDER_DIR = ROOT / "ladder"
MACE_MODEL = Path("/home/Ubuntu/UrsaMLFF/mlff_model_finetuning/MACE/foundation_models/mace-omat-0-medium.model")


def prepare_patch_tensors(plist: list[dict]) -> list[dict]:
    out = []
    for p in plist:
        xy = np.array(p["xy_A"], dtype=np.float64)
        pos = torch.zeros((len(xy), 3), dtype=torch.float64)
        pos[:, :2] = torch.tensor(xy, dtype=torch.float64)
        sp = torch.tensor(p["species"], dtype=torch.long)
        free = torch.tensor(p["free_mask"], dtype=torch.bool)
        out.append({
            "pos": pos,
            "sp": sp,
            "free": free,
            "kind": p["kind"],
            "split": p["split"],
            "site_id": p.get("site_id", -1),
        })
    return out


def eval_patch_set(pot, items: list[dict], max_steps: int = 80) -> dict:
    rmsds, pred_b, obs_b = [], [], []
    for it in items:
        zk = 1.0 if it["kind"] == "si3" else (0.15 if it["kind"] == "si2_edge" else 0.0)
        rel, _, _ = relax_structure(pot, it["pos"], it["sp"], free_mask=it["free"], cell=None, max_steps=max_steps, z_kick=zk)
        diff2 = rel[it["free"], :2] - it["pos"][it["free"], :2]
        rmsd = float(torch.sqrt((diff2 * diff2).sum(dim=-1).mean()).item())
        rmsds.append(rmsd)
        if it["kind"] in ("si3", "si2_edge"):
            nb = 3 if it["kind"] == "si3" else 2
            c_mask = it["sp"] == 0
            dp = torch.topk(torch.norm(rel[c_mask, :2] - rel[0, :2], dim=1), k=nb, largest=False).values
            do = torch.topk(torch.norm(it["pos"][c_mask, :2] - it["pos"][0, :2], dim=1), k=nb, largest=False).values
            pred_b.extend(dp.tolist())
            obs_b.extend(do.tolist())
    res = {
        "n": len(items),
        "rmsd_mean_A": round(float(np.mean(rmsds)), 4) if rmsds else None,
        "rmsd_median_A": round(float(np.median(rmsds)), 4) if rmsds else None,
    }
    if pred_b:
        res["pred_sic_A"] = round(float(np.mean(pred_b)), 4)
        res["obs_sic_A"] = round(float(np.mean(obs_b)), 4)
        res["bond_mae_A"] = round(float(np.mean(np.abs(np.array(pred_b) - np.array(obs_b)))), 4)
        res["bond_bias_A"] = round(float(np.mean(pred_b) - np.mean(obs_b)), 4)
    return res


def eval_physics_dft_fidelity(pot) -> dict:
    """Measure physical fidelity against independent PBE DFT & MACE benchmarks."""
    # Periodic 3-fold Si
    pos3, sp3, cell3 = make_si3_cell()
    free3 = torch.ones(len(pos3), dtype=torch.bool)
    free3[-1] = False
    rel3, e3_eq, _ = relax_structure(pot, pos3, sp3, free_mask=free3, cell=cell3, max_steps=160, z_kick=1.0)
    g3 = measure_si_geometry(rel3, sp3, cell3, 3)

    # Constrained Si-C stretch stiffness k_SiC (3-fold, scaling the 3 Si-C bonds by ±2%)
    si_i = int(torch.where(sp3 == 1)[0][0].item())
    # Find 3 nearest C neighbors
    p3 = rel3.numpy()
    c3 = cell3.numpy()
    inv_c3 = np.linalg.inv(c3)
    diff = p3 - p3[si_i]
    frac = diff @ inv_c3
    frac -= np.round(frac)
    dv = frac @ c3
    d3 = np.linalg.norm(dv, axis=1)
    nbrs = [int(k) for k in np.argsort(d3) if k != si_i][:3]
    r0_3d = float(np.mean(d3[nbrs]))
    # Keep Si and its 3 C neighbors fixed at scaled bond vectors, relax the other 46 C atoms
    free_scan = torch.ones(len(pos3), dtype=torch.bool)
    free_scan[si_i] = False
    for nb in nbrs:
        free_scan[nb] = False
    rs_s, es_s = [], []
    for sc in (0.98, 1.00, 1.02):
        p_init = rel3.clone()
        for nb in nbrs:
            # Shift nb radially away from Si along minimum-image vector
            v = torch.tensor(dv[nb], dtype=torch.float64)
            p_init[nb] = rel3[nb] + (sc - 1.0) * v
        _, e_sc, _ = relax_structure(pot, p_init, sp3, free_mask=free_scan, cell=cell3, max_steps=80)
        rs_s.append(r0_3d * sc)
        es_s.append(e_sc / 3.0)
    # 3-point finite difference curvature k = d2U/dr2
    dr_step = rs_s[2] - rs_s[1]
    k_si3 = float((es_s[2] - 2.0 * es_s[1] + es_s[0]) / (dr_step * dr_step))

    # Periodic 2-fold pore-edge Si
    pos2, sp2, cell2 = make_si2_pore_cell()
    free2 = torch.ones(len(pos2), dtype=torch.bool)
    free2[-1] = False
    rel2, _, _ = relax_structure(pot, pos2, sp2, free_mask=free2, cell=cell2, max_steps=160, z_kick=0.2)
    g2 = measure_si_geometry(rel2, sp2, cell2, 2)

    # Compare against PBE DFT reference: si3 r3d=1.7626, r_proj=1.6129, z=1.286; si2 (MACE) r3d=1.828, z=0.082
    dft_geom_err = float(
        math.sqrt(
            (
                (g3["r3d_mean_A"] - 1.7626) ** 2
                + (g3["r_proj_mean_A"] - 1.6129) ** 2
                + 0.25 * (g3["height_A"] - 1.286) ** 2
                + (g2["r3d_mean_A"] - 1.828) ** 2
                + 0.25 * (g2["height_A"] - 0.082) ** 2
            )
            / 5.0
        )
    )
    return {
        "si3_r3d_A": g3["r3d_mean_A"],
        "si3_r_proj_A": g3["r_proj_mean_A"],
        "si3_height_A": g3["height_A"],
        "si3_k_eV_A2": round(k_si3, 2),
        "si2_r3d_A": g2["r3d_mean_A"],
        "si2_r_proj_A": g2["r_proj_mean_A"],
        "si2_height_A": g2["height_A"],
        "dft_geom_rmse_A": round(dft_geom_err, 4),
    }


def fit_rung1_morse(train_si3: list[dict], train_si2: list[dict]) -> tuple[MorsePairPotential, dict]:
    print("\n--- Inverse-fitting Rung 1 (Pair Morse: r0_SiC, alpha_SiC) to STEM train patches ---", flush=True)
    pot = MorsePairPotential()
    # Subsample 8 si3 + 8 si2 train patches for fast optimization
    sub = train_si3[:8] + train_si2[:8]
    history = []

    def obj(x):
        r0_sic, alpha_sic = x
        if not (1.35 <= r0_sic <= 2.15 and 0.8 <= alpha_sic <= 3.8):
            return 10.0
        with torch.no_grad():
            pot.r0.data[1] = r0_sic
            pot.alpha.data[1] = alpha_sic
        rmsds = []
        for it in sub:
            zk = 1.0 if it["kind"] == "si3" else 0.15
            rel, _, _ = relax_structure(pot, it["pos"], it["sp"], free_mask=it["free"], max_steps=60, z_kick=zk)
            d2 = rel[it["free"], :2] - it["pos"][it["free"], :2]
            rmsds.append(float(torch.sqrt((d2 * d2).sum(dim=-1).mean()).item()))
        loss = float(np.mean(rmsds))
        history.append(loss)
        return loss

    x0 = np.array([1.773, 2.160])
    res = minimize(obj, x0, method="Nelder-Mead", options={"maxiter": 28, "xatol": 1e-2, "fatol": 1e-3})
    with torch.no_grad():
        pot.r0.data[1] = float(res.x[0])
        pot.alpha.data[1] = float(res.x[1])
    info = {
        "r0_SiC_A": round(float(res.x[0]), 4),
        "alpha_SiC_invA": round(float(res.x[1]), 4),
        "train_loss_start": round(history[0], 4),
        "train_loss_end": round(float(res.fun), 4),
        "n_evals": len(history),
    }
    print(f"  Morse fit done: {info}", flush=True)
    return pot, info


def fit_rung3_tersoff(
    train_si3: list[dict],
    train_si2: list[dict],
    use_dft_anchor: bool,
    label: str,
) -> tuple[TersoffPotential, dict]:
    print(f"\n--- Inverse-fitting Rung 3 ({label}, 5 params) via 3D Relax-and-Compare ---", flush=True)
    pot = TersoffPotential()
    # Site-balanced training subset: 1 representative patch per distinct training site_id
    def one_per_site(items, limit):
        seen, out = set(), []
        for it in items:
            sid = it["site_id"]
            if sid not in seen:
                seen.add(sid)
                out.append(it)
            if len(out) >= limit:
                break
        return out

    sub_si3 = one_per_site(train_si3, 8)
    sub_si2 = one_per_site(train_si2, 8)
    print(f"    Optimizing on {len(sub_si3)} distinct si3 + {len(sub_si2)} distinct si2_edge train sites", flush=True)
    # Prebuild periodic si3 & si2 cells if DFT anchor is active
    pos3, sp3, cell3 = make_si3_cell()
    free3 = torch.ones(len(pos3), dtype=torch.bool)
    free3[-1] = False
    pos2, sp2, cell2 = make_si2_pore_cell()
    free2 = torch.ones(len(pos2), dtype=torch.bool)
    free2[-1] = False

    history = []

    def set_params(x):
        with torch.no_grad():
            pot.chi_SiC.data.fill_(float(x[0]))
            pot.lam1_SiC_shift.data.fill_(float(x[1]))
            pot.lam2_SiC_shift.data.fill_(float(x[2]))
            pot.h_Si.data.fill_(float(x[3]))
            pot.log_c_Si_scale.data.fill_(float(x[4]))

    def obj(x):
        # Physical parameter bounds
        chi, dl1, dl2, h_si, lcs = x
        if not (0.75 <= chi <= 1.25 and -0.45 <= dl1 <= 0.45 and -0.45 <= dl2 <= 0.45 and -0.95 <= h_si <= -0.15 and -1.5 <= lcs <= 1.5):
            return 10.0
        # Ensure lam1 > lam2 + 0.35 so Morse/Tersoff stays strictly repulsive at short r
        if (0.5 * (3.4879 + 2.4799) + dl1) <= (0.5 * (2.2119 + 1.7322) + dl2) + 0.35:
            return 10.0
        set_params(x)

        rmsd_3, b_err_3 = [], []
        for it in sub_si3:
            rel, _, _ = relax_structure(pot, it["pos"], it["sp"], free_mask=it["free"], max_steps=40, z_kick=1.0)
            d2 = rel[it["free"], :2] - it["pos"][it["free"], :2]
            rmsd_3.append(float(torch.sqrt((d2 * d2).sum(dim=-1).mean()).item()))
            c_mask = it["sp"] == 0
            dp = torch.topk(torch.norm(rel[c_mask, :2] - rel[0, :2], dim=1), k=3, largest=False).values.mean().item()
            do = torch.topk(torch.norm(it["pos"][c_mask, :2] - it["pos"][0, :2], dim=1), k=3, largest=False).values.mean().item()
            b_err_3.append((dp - do) ** 2)

        rmsd_2, b_err_2 = [], []
        for it in sub_si2:
            rel, _, _ = relax_structure(pot, it["pos"], it["sp"], free_mask=it["free"], max_steps=40, z_kick=0.15)
            d2 = rel[it["free"], :2] - it["pos"][it["free"], :2]
            rmsd_2.append(float(torch.sqrt((d2 * d2).sum(dim=-1).mean()).item()))
            c_mask = it["sp"] == 0
            dp = torch.topk(torch.norm(rel[c_mask, :2] - rel[0, :2], dim=1), k=2, largest=False).values.mean().item()
            do = torch.topk(torch.norm(it["pos"][c_mask, :2] - it["pos"][0, :2], dim=1), k=2, largest=False).values.mean().item()
            b_err_2.append((dp - do) ** 2)

        stem_loss = 0.5 * (float(np.mean(rmsd_3)) + float(np.mean(rmsd_2))) + 0.5 * math.sqrt(
            0.5 * (float(np.mean(b_err_3)) + float(np.mean(b_err_2)))
        )

        dft_pen = 0.0
        if use_dft_anchor:
            rel3, _, _ = relax_structure(pot, pos3, sp3, free_mask=free3, cell=cell3, max_steps=60, z_kick=1.0)
            g3 = measure_si_geometry(rel3, sp3, cell3, 3)
            rel2, _, _ = relax_structure(pot, pos2, sp2, free_mask=free2, cell=cell2, max_steps=60, z_kick=0.2)
            g2 = measure_si_geometry(rel2, sp2, cell2, 2)
            # Weak 3D anchor: keeps 3-fold Si buckled near PBE (r3d=1.763, z=1.29) and 2-fold edge flat (z~0.08, r3d~1.83)
            dft_pen = 0.35 * (
                abs(g3["r3d_mean_A"] - 1.7626)
                + 0.35 * abs(g3["height_A"] - 1.286)
                + 0.5 * abs(g2["r3d_mean_A"] - 1.828)
                + 0.35 * abs(g2["height_A"] - 0.082)
            )
        total = stem_loss + dft_pen
        history.append((float(total), float(stem_loss), float(dft_pen)))
        if len(history) % 10 == 1:
            print(f"    eval {len(history):3d}: total={total:.4f} (stem={stem_loss:.4f}, dft={dft_pen:.4f}) x={np.round(x, 3)}", flush=True)
        return total

    x0 = np.array([0.9776, 0.0, 0.0, -0.59825, 0.0])
    # Initial simplex tailored to physical scales of the 5 parameters
    init_simplex = np.tile(x0, (6, 1))
    steps = [0.06, 0.12, 0.12, 0.15, 0.35]
    for i, s in enumerate(steps):
        init_simplex[i + 1, i] += s

    res = minimize(
        obj,
        x0,
        method="Nelder-Mead",
        options={"initial_simplex": init_simplex, "maxfev": 55, "xatol": 5e-3, "fatol": 5e-4},
    )
    set_params(res.x)
    info = {
        "params": pot.get_param_dict(),
        "loss_start": round(history[0][0], 4),
        "loss_end": round(float(res.fun), 4),
        "stem_loss_start": round(history[0][1], 4),
        "stem_loss_end": round(min(h[1] for h in history[-5:]), 4),
        "n_evals": len(history),
    }
    print(f"  {label} done: {info}", flush=True)
    return pot, info


def stress_test_rung4_mace(train_patches: list[dict], test_patches: list[dict]) -> dict:
    """Fine-tune MACE-OMAT-0 readout heads (2,192 / 9.06M params) on static 2D STEM train patches.

    Demonstrates the expressiveness vs. data-identifiability tradeoff directly:
    minimizing static-equilibrium forces F_xy(R_STEM) -> 0 on noisy 2D STEM frames
    rapidly drives down train STEM force residual while degrading held-out STEM relaxation
    accuracy and PBE DFT stiffness k_CC (noise-softening + catastrophic forgetting).
    """
    from mace.calculators import MACECalculator
    from mace.data import AtomicData, config_from_atoms
    from mace.tools import AtomicNumberTable, torch_geometric

    print("\n--- Stress-testing Rung 4 (MACE-OMAT-0 MLFF) inverse fine-tuning on 50-frame STEM train patches ---", flush=True)
    calc = MACECalculator(model_paths=[str(MACE_MODEL)], device="cpu", default_dtype="float64")
    model = calc.models[0]
    model.to(torch.float64)
    z_table = AtomicNumberTable([int(z) for z in model.atomic_numbers])
    r_max = float(model.r_max)

    # Freeze all 9.06M params except the 2,192 readout weights (0.024% of model)
    trainable = []
    for name, p in model.named_parameters():
        if "readouts" in name:
            p.requires_grad_(True)
            trainable.append(p)
        else:
            p.requires_grad_(False)
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"  MACE params: {n_trainable:,} trainable / {n_total:,} total (readout heads only)", flush=True)

    def make_batch(it: dict):
        xy = it["pos"].numpy()
        syms = ["Si" if int(s) == 1 else "C" for s in it["sp"].numpy()]
        atoms = Atoms(symbols=syms, positions=xy, pbc=False)
        cfg = config_from_atoms(atoms)
        data = AtomicData.from_config(cfg, z_table=z_table, cutoff=r_max)
        loader = torch_geometric.dataloader.DataLoader([data], batch_size=1, shuffle=False)
        return next(iter(loader)).to("cpu")

    # Use 12 train patches (6 si3 + 6 si2) & 8 held-out test patches (4 si3 + 4 si2)
    train_sub = [p for p in train_patches if p["kind"] == "si3"][:6] + [p for p in train_patches if p["kind"] == "si2_edge"][:6]
    test_sub = [p for p in test_patches if p["kind"] == "si3"][:4] + [p for p in test_patches if p["kind"] == "si2_edge"][:4]
    train_batches = [(make_batch(it), it["free"].clone()) for it in train_sub]
    test_batches = [(make_batch(it), it["free"].clone()) for it in test_sub]

    # Prebuild graphene C-C curve check (3 points around 1.42 Å -> fast r0_CC, k_CC check!)
    def check_mace_physics_and_stem() -> dict:
        model.eval()
        # 1. C-C stiffness k_CC & r0_CC from primitive 2-atom graphene cell (instant!)
        rs_cc = [1.40, 1.42, 1.44]
        es_cc = []
        for r_b in rs_cc:
            g = graphene(formula="C2", a=r_b * math.sqrt(3.0), size=(1, 1, 1), vacuum=10.0)
            g.calc = calc
            es_cc.append(float(g.get_potential_energy()) / 3.0)
        coef = np.polyfit(rs_cc, es_cc, 2)
        k_cc = float(2.0 * coef[0])
        r0_cc = float(-coef[1] / (2.0 * coef[0])) if abs(coef[0]) > 1e-4 else float("nan")

        # 2. Train & test static force RMS on core atoms
        def force_rms(blist):
            vals = []
            for b, fm in blist:
                b2 = b.clone()
                b2["positions"] = b2["positions"].clone().detach().requires_grad_(True)
                out = model(b2, training=False, compute_force=True)
                f_xy = out["forces"][fm, :2].detach()
                vals.append(float(torch.sqrt((f_xy * f_xy).mean()).item()))
            return float(np.mean(vals))

        tr_f = force_rms(train_batches)
        te_f = force_rms(test_batches)

        # 3. Held-out test STEM patch relaxed RMSD (4 si3 + 2 si2, fast 25 BFGS steps)
        rmsds = []
        for it in test_sub[:6]:
            pos = it["pos"].numpy().copy()
            if it["kind"] == "si3":
                pos[0, 2] = 0.8
            elif it["kind"] == "si2_edge":
                pos[0, 2] = 0.15
            syms = ["Si" if int(s) == 1 else "C" for s in it["sp"].numpy()]
            atoms = Atoms(symbols=syms, positions=pos, pbc=False)
            fixed_idx = np.where(~it["free"].numpy())[0].tolist()
            atoms.set_constraint(FixAtoms(indices=fixed_idx))
            atoms.calc = calc
            try:
                BFGS(atoms, logfile=None).run(fmax=0.05, steps=25)
                rel = atoms.get_positions()
                d2 = rel[it["free"].numpy(), :2] - pos[it["free"].numpy(), :2]
                rmsd = float(np.sqrt(np.mean(np.sum(d2**2, axis=1))))
            except Exception:
                rmsd = float("nan")
            rmsds.append(rmsd)

        return {
            "train_force_rms_eV_A": round(tr_f, 4),
            "test_force_rms_eV_A": round(te_f, 4),
            "test_relaxed_rmsd_A": round(float(np.nanmean(rmsds)), 4),
            "k_CC_eV_A2": round(k_cc, 2),
            "r0_CC_A": round(r0_cc, 4) if np.isfinite(r0_cc) else None,
            "k_CC_error_pct": round(100.0 * abs(k_cc - 45.97) / 45.97, 1),
        }

    opt = torch.optim.Adam(trainable, lr=5e-3)
    curve = []
    # Step 0 (zero-shot MACE)
    m0 = check_mace_physics_and_stem()
    m0["epoch"] = 0
    curve.append(m0)
    print(f"  Epoch  0 (zero-shot): {m0}", flush=True)

    for epoch in range(1, 21):
        model.train()
        opt.zero_grad()
        total_loss = torch.tensor(0.0, dtype=torch.float64)
        for b, fm in train_batches:
            b2 = b.clone()
            b2["positions"] = b2["positions"].clone().detach().requires_grad_(True)
            out = model(b2, training=True, compute_force=True)
            f_xy = out["forces"][fm, :2]
            total_loss = total_loss + (f_xy * f_xy).mean()
        total_loss = total_loss / len(train_batches)
        total_loss.backward()
        opt.step()

        if epoch in (3, 6, 12, 20):
            mk = check_mace_physics_and_stem()
            mk["epoch"] = epoch
            curve.append(mk)
            print(f"  Epoch {epoch:2d} (STEM-FT):  {mk}", flush=True)

    return {
        "n_total_params": n_total,
        "n_trainable_readout_params": n_trainable,
        "n_train_patches": len(train_sub),
        "n_test_patches": len(test_sub),
        "learning_curve": curve,
    }


def main():
    t0 = time.time()
    patches_data = json.loads((LADDER_DIR / "patches.json").read_text())
    si3_all = prepare_patch_tensors(patches_data["patches"]["si3"])
    si2_all = prepare_patch_tensors(patches_data["patches"]["si2_edge"])
    c57_all = prepare_patch_tensors(patches_data["patches"]["c57"][:24])
    bulk_all = prepare_patch_tensors(patches_data["patches"]["bulk_c"][:20])

    train_si3 = [p for p in si3_all if p["split"] == "train"]
    test_si3 = [p for p in si3_all if p["split"] == "test"]
    train_si2 = [p for p in si2_all if p["split"] == "train"]
    test_si2 = [p for p in si2_all if p["split"] == "test"]
    print(
        f"Leak-free physical-site split: si3 train={len(train_si3)} / test={len(test_si3)}, "
        f"si2_edge train={len(train_si2)} / test={len(test_si2)}",
        flush=True,
    )

    out = {
        "split_counts": {
            "si3_train": len(train_si3),
            "si3_test": len(test_si3),
            "si2_train": len(train_si2),
            "si2_test": len(test_si2),
        }
    }

    # --- Rung 1: Morse before & after STEM fitting ---
    morse_init = MorsePairPotential()
    out["rung1_morse_init"] = {
        "train_si3": eval_patch_set(morse_init, train_si3),
        "test_si3": eval_patch_set(morse_init, test_si3),
        "train_si2": eval_patch_set(morse_init, train_si2),
        "test_si2": eval_patch_set(morse_init, test_si2),
        "physics": eval_physics_dft_fidelity(morse_init),
    }
    morse_fit, morse_fit_info = fit_rung1_morse(train_si3, train_si2)
    out["rung1_morse_stem_fit"] = {
        "fit_info": morse_fit_info,
        "train_si3": eval_patch_set(morse_fit, train_si3),
        "test_si3": eval_patch_set(morse_fit, test_si3),
        "train_si2": eval_patch_set(morse_fit, train_si2),
        "test_si2": eval_patch_set(morse_fit, test_si2),
        "physics": eval_physics_dft_fidelity(morse_fit),
    }

    # --- Rung 3a: Tersoff baseline (literature/DFT init) ---
    ters_init = TersoffPotential()
    out["rung3a_tersoff_init"] = {
        "params": ters_init.get_param_dict(),
        "train_si3": eval_patch_set(ters_init, train_si3),
        "test_si3": eval_patch_set(ters_init, test_si3),
        "train_si2": eval_patch_set(ters_init, train_si2),
        "test_si2": eval_patch_set(ters_init, test_si2),
        "c57": eval_patch_set(ters_init, c57_all),
        "bulk_c": eval_patch_set(ters_init, bulk_all),
        "physics": eval_physics_dft_fidelity(ters_init),
    }
    print(f"Tersoff init physics: {out['rung3a_tersoff_init']['physics']}", flush=True)

    # --- Rung 3b: Tersoff pure STEM inverse fit ---
    ters_stem, info_stem = fit_rung3_tersoff(train_si3, train_si2, use_dft_anchor=False, label="Tersoff STEM-only")
    out["rung3b_tersoff_stem_only"] = {
        "fit_info": info_stem,
        "train_si3": eval_patch_set(ters_stem, train_si3),
        "test_si3": eval_patch_set(ters_stem, test_si3),
        "train_si2": eval_patch_set(ters_stem, train_si2),
        "test_si2": eval_patch_set(ters_stem, test_si2),
        "c57": eval_patch_set(ters_stem, c57_all),
        "bulk_c": eval_patch_set(ters_stem, bulk_all),
        "physics": eval_physics_dft_fidelity(ters_stem),
    }
    print(f"Tersoff STEM-only test si3={out['rung3b_tersoff_stem_only']['test_si3']} test si2={out['rung3b_tersoff_stem_only']['test_si2']}", flush=True)
    print(f"Tersoff STEM-only physics: {out['rung3b_tersoff_stem_only']['physics']}", flush=True)

    # --- Rung 3c: Tersoff Hybrid (STEM + weak 3D DFT anchor) ---
    ters_hyb, info_hyb = fit_rung3_tersoff(train_si3, train_si2, use_dft_anchor=True, label="Tersoff Hybrid STEM+DFT")
    out["rung3c_tersoff_hybrid"] = {
        "fit_info": info_hyb,
        "train_si3": eval_patch_set(ters_hyb, train_si3),
        "test_si3": eval_patch_set(ters_hyb, test_si3),
        "train_si2": eval_patch_set(ters_hyb, train_si2),
        "test_si2": eval_patch_set(ters_hyb, test_si2),
        "c57": eval_patch_set(ters_hyb, c57_all),
        "bulk_c": eval_patch_set(ters_hyb, bulk_all),
        "physics": eval_physics_dft_fidelity(ters_hyb),
    }
    print(f"Tersoff Hybrid test si3={out['rung3c_tersoff_hybrid']['test_si3']} test si2={out['rung3c_tersoff_hybrid']['test_si2']}", flush=True)
    print(f"Tersoff Hybrid physics: {out['rung3c_tersoff_hybrid']['physics']}", flush=True)

    # --- Rung 4: MACE-OMAT-0 MLFF static-STEM fine-tuning stress test ---
    out["rung4_mace_stress_test"] = stress_test_rung4_mace(train_si3 + train_si2, test_si3 + test_si2)

    out["elapsed_s"] = round(time.time() - t0, 1)
    (LADDER_DIR / "step3_inverse.json").write_text(json.dumps(out, indent=2))
    print(f"\nSaved {LADDER_DIR / 'step3_inverse.json'} in {out['elapsed_s']} s", flush=True)


if __name__ == "__main__":
    main()
