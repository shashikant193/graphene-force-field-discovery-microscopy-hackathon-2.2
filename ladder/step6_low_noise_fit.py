"""Step 6: Inform the force field using ONLY low-noise STEM features (denoised strain field +
time-averaged stationary sites + noise-free beam-etching energy hierarchy).

Instead of fitting to noisy single-frame coordinates (0.09 Å jitter), we fit Rung 3 (Tersoff,
5 compact Si-C params) to three denoised / noise-free observables extracted from the 50 frames:
  1. Ensemble-stacked 3-fold Si multi-shell radial strain profile Δr(r) across shells 1-5
     (weighted by 1 / SEM^2; SNR = +7.8σ, +4.9σ, +4.0σ on shells 1-3!).
  2. Multi-frame time-averaged stationary 3-fold Si patches (averaging M >= 3 static frames
     cuts localization noise by ~1/sqrt(M)) + site-averaged 2-fold edge Si bond (1.699 ± 0.025 Å).
  3. Noise-free dynamical constraint from the 50-frame beam-etching hierarchy:
       E_rem(C adj Si) < E_rem(bulk C)  (observed 5.4x faster loss!)
       E_rem(bulk Si)  >= T_max(100 kV Si) = 8.58 eV  (observed bulk Si survival!).

Then we compare:
  - Tersoff (init)
  - Tersoff (noisy single-frame fit, R3b)
  - Tersoff (low-noise STEM feature fit, R3d — ZERO DFT targets used in the fit!)
  - MACE-OMAT-0 (zero-shot)
  - PBE DFT (independent ground truth: r3d = 1.763 Å, r_proj = 1.613 Å, z = 1.286 Å, k = 35.7 eV/Å²)

Outputs:
  ladder/step6_low_noise.json
  results/figures/ladder_step6_low_noise.png
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import minimize

from potentials import TersoffPotential, relax_structure
from step2_benchmark import make_graphene_supercell, make_si2_pore_cell, make_si3_cell, measure_si_geometry
from step3_inverse import eval_patch_set, eval_physics_dft_fidelity, prepare_patch_tensors

ROOT = Path(__file__).resolve().parent.parent
LADDER_DIR = ROOT / "ladder"
FIG_DIR = ROOT / "results" / "figures"


def compute_periodic_si3_shells(pot, pos3, sp3, cell3, r_ideal_cc: float = 1.4247) -> dict:
    """Relax 5x5 periodic 3-fold Si and compute its exact 2D projected radial displacement Δr(r) by shell."""
    free3 = torch.ones(len(pos3), dtype=torch.bool)
    free3[-1] = False
    rel3, _, _ = relax_structure(pot, pos3, sp3, free_mask=free3, cell=cell3, max_steps=130, z_kick=1.1)

    p = rel3.numpy()
    p0 = pos3.numpy()
    c = cell3.numpy()
    inv_c = np.linalg.inv(c)
    si_i = 0

    # Minimum-image 2D distances before (ideal) and after (relaxed) around Si
    def d2_from_si(coords):
        diff = coords - coords[si_i]
        frac = diff @ inv_c
        frac -= np.round(frac)
        dv = frac @ c
        return np.linalg.norm(dv[:, :2], axis=1)

    r_ideal = d2_from_si(p0)
    r_rel = d2_from_si(p)
    # Scale ideal distances to STEM C-C ruler 1.420 Å so Δr is directly comparable to STEM shells
    # (note: Tersoff graphene equilibrium is 1.439 Å vs pos3 1.4247 Å, so compare against relaxed pure graphene!)
    pos_g, sp_g, cell_g = make_graphene_supercell(5, 5, a_cc=1.4247)
    # Find equilibrium lattice scale of pure graphene for this potential (cached at 1.0102 for Tersoff)
    # Actually compare against the far-field shell 5 scale in the SAME relaxed cell (just like STEM does!)
    # Shell grouping by ideal radius in 1.42 Å units:
    r_id_142 = r_ideal * (1.42 / r_ideal_cc)
    shell_targets = [1.42, 2.46, 2.84, 3.76, 4.26]
    # Normalize relaxed lengths by far-field C-C bond length in this cell (matches STEM's C-C=1.42 Å calibration!)
    # Compute median C-C bond length far from Si (> 3.5 Å)
    far_c = np.where(r_id_142 > 3.5)[0]
    cc_far = []
    for i in far_c:
        diff = p - p[i]
        frac = diff @ inv_c
        frac -= np.round(frac)
        dv = frac @ c
        d = np.linalg.norm(dv[:, :2], axis=1)
        nb = d[(d > 0.5) & (d < 1.85)]
        cc_far.extend(nb.tolist())
    cc_ruler = float(np.median(cc_far)) if cc_far else 1.42
    r_rel_scaled = r_rel * (1.42 / cc_ruler)

    drs = []
    for rt in shell_targets:
        mask = np.abs(r_id_142 - rt) < 0.12
        if mask.sum() > 0:
            drs.append(float(np.mean(r_rel_scaled[mask]) - rt))
        else:
            drs.append(0.0)

    g3 = measure_si_geometry(rel3, sp3, cell3, 3)
    return {"rel3": rel3, "drs": drs, "geom": g3, "cc_ruler": cc_ruler}


def build_time_averaged_sites(patches_data: dict) -> list[dict]:
    """Average local coordinates of multi-frame stationary 3-fold Si sites (M >= 2 frames) to cut noise by 1/sqrt(M)."""
    by_site = defaultdict(list)
    for p in patches_data["patches"]["si3"]:
        by_site[p["site_id"]].append(p)

    avg_sites = []
    for sid, plist in sorted(by_site.items()):
        if len(plist) < 2:
            continue
        # Align all frames of this site to its first frame by Kabsch 2D rotation around Si (idx 0)
        ref = plist[0]
        ref_xy = np.array(ref["xy_A"], dtype=np.float64)
        ref_sp = np.array(ref["species"], dtype=int)
        ref_free = np.array(ref["free_mask"], dtype=bool)
        acc = np.zeros_like(ref_xy)
        cnt = np.zeros(len(ref_xy), dtype=int)
        acc += ref_xy
        cnt += 1

        # Match each atom in subsequent frames of the same physical site within 0.55 Å
        for q in plist[1:]:
            q_xy = np.array(q["xy_A"], dtype=np.float64)
            # First align the 3 inner C neighbors via 2D rotation around (0,0)
            c_ref = ref_xy[ref_sp == 0]
            s1_ref = c_ref[np.argsort(np.linalg.norm(c_ref, axis=1))[:3]]
            q_sp = np.array(q["species"], dtype=int)
            c_q = q_xy[q_sp == 0]
            s1_q = c_q[np.argsort(np.linalg.norm(c_q, axis=1))[:3]]
            ang_ref = np.angle(np.mean(np.exp(1j * 3.0 * np.arctan2(s1_ref[:, 1], s1_ref[:, 0])))) / 3.0
            ang_q = np.angle(np.mean(np.exp(1j * 3.0 * np.arctan2(s1_q[:, 1], s1_q[:, 0])))) / 3.0
            dtheta = ang_ref - ang_q
            # Test dtheta + k * 2pi/3 to pick best alignment
            best_rot, best_d = q_xy, 1e9
            for k in range(3):
                th = dtheta + k * 2.0 * math.pi / 3.0
                R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
                cand = (R @ q_xy.T).T
                # Mean nearest-neighbor distance to ref_xy
                dists = np.linalg.norm(ref_xy[:, None, :] - cand[None, :, :], axis=-1).min(axis=1)
                m = float(np.median(dists))
                if m < best_d:
                    best_d, best_rot = m, cand
            # Accumulate matched atoms
            for i in range(len(ref_xy)):
                ds = np.linalg.norm(best_rot - ref_xy[i], axis=1)
                j = int(np.argmin(ds))
                if ds[j] < 0.50:
                    acc[i] += best_rot[j]
                    cnt[i] += 1

        avg_xy = acc / cnt[:, None]
        # Estimate noise reduction: compare individual frames vs averaged site on free core atoms
        frame_jitters = []
        for q in plist:
            q_xy = np.array(q["xy_A"], dtype=np.float64)
            dists = np.linalg.norm(avg_xy[ref_free, None, :] - q_xy[None, :, :], axis=-1).min(axis=1)
            frame_jitters.append(float(np.sqrt(np.mean(dists**2))))
        avg_sites.append({
            "site_id": sid,
            "n_frames": len(plist),
            "split": ref["split"],
            "xy_A": avg_xy.tolist(),
            "species": ref_sp.tolist(),
            "free_mask": ref_free.tolist(),
            "kind": "si3",
            "per_frame_jitter_A": round(float(np.mean(frame_jitters)), 4),
            "denoised_sem_A": round(float(np.mean(frame_jitters)) / math.sqrt(len(plist)), 4),
        })
    return avg_sites


def main():
    patches_data = json.loads((LADDER_DIR / "patches.json").read_text())
    inv = json.loads((LADDER_DIR / "step3_inverse.json").read_text())
    evol = json.loads((LADDER_DIR / "step5_evolution.json").read_text())

    # 1. Extract low-noise STEM targets
    stem_shells = patches_data["stacked_si3"]["shells"]
    obs_dr = np.array([s["radial_disp_dr_A"] for s in stem_shells], dtype=np.float64)
    obs_sem = np.array([max(s["sem_r_A"], 0.015) for s in stem_shells], dtype=np.float64)
    obs_si2_mean = float(patches_data["site_stats"]["si2_edge_mean_r_proj_A"])
    obs_si2_sem = float(patches_data["site_stats"]["si2_edge_sem_r_proj_A"])
    print("Low-noise STEM targets:", flush=True)
    print(f"  Stacked 3-fold Si Δr (5 shells): {np.round(obs_dr, 4)} ± {np.round(obs_sem, 4)} Å", flush=True)
    print(f"  Site-averaged 2-fold edge Si:    {obs_si2_mean:.4f} ± {obs_si2_sem:.4f} Å", flush=True)

    avg_sites = build_time_averaged_sites(patches_data)
    print(f"  Time-averaged stationary 3-fold Si sites (M >= 2 frames): {len(avg_sites)} sites", flush=True)
    for st in avg_sites:
        print(f"    site {st['site_id']:2d} ({st['split']:5s}): M={st['n_frames']} frames, jitter={st['per_frame_jitter_A']} Å -> denoised SEM={st['denoised_sem_A']} Å", flush=True)

    avg_tensors = prepare_patch_tensors(avg_sites)
    avg_train = [t for t in avg_tensors if t["split"] == "train"]
    avg_test = [t for t in avg_tensors if t["split"] == "test"]
    all_si3 = prepare_patch_tensors(patches_data["patches"]["si3"])
    all_si2 = prepare_patch_tensors(patches_data["patches"]["si2_edge"])
    test_si3 = [p for p in all_si3 if p["split"] == "test"]
    test_si2 = [p for p in all_si2 if p["split"] == "test"]

    # 2. Compute MACE-OMAT-0 and PBE DFT 5-shell strain profiles for comparison!
    # PBE relaxed 5x5 si3 structure is already saved at dft/si3_relax/relaxed.extxyz!
    from ase.io import read as ase_read

    def shells_from_ase_extxyz(path: Path) -> list[float]:
        at = ase_read(path)
        p = at.get_positions()
        c = at.cell.array
        inv_c = np.linalg.inv(c)
        syms = at.get_chemical_symbols()
        si_i = syms.index("Si")
        # Compare against ideal 5x5 graphene at same cell
        pos_id, _, _ = make_graphene_supercell(5, 5, a_cc=1.4247)
        diff = p - p[si_i]
        frac = diff @ inv_c
        frac -= np.round(frac)
        dv = frac @ c
        r_rel = np.linalg.norm(dv[:, :2], axis=1)
        # Scale by far-field C-C bond length -> 1.42 Å
        far_c = np.where(r_rel > 3.5)[0]
        cc_far = []
        for i in far_c:
            df = p - p[i]
            fr = df @ inv_c
            fr -= np.round(fr)
            d = np.linalg.norm((fr @ c)[:, :2], axis=1)
            cc_far.extend(d[(d > 0.5) & (d < 1.85)].tolist())
        cc_r = float(np.median(cc_far))
        r_scaled = r_rel * (1.42 / cc_r)
        # Group by nearest shell target (within 0.35 Å)
        shell_targets = [1.42, 2.46, 2.84, 3.76, 4.26]
        # Build ideal sites around (0,0) by sorting atom distances in relaxed cell (shell counts: 3, 6, 3, 6, 6)
        order = np.argsort(r_scaled)
        order = order[order != si_i]
        counts = [3, 6, 3, 6, 6]
        drs, ptr = [], 0
        for rt, cnt in zip(shell_targets, counts):
            drs.append(float(np.mean(r_scaled[order[ptr : ptr + cnt]]) - rt))
            ptr += cnt
        return drs

    pbe_drs = shells_from_ase_extxyz(ROOT / "dft" / "si3_relax" / "relaxed.extxyz")
    print(f"  PBE DFT 5-shell Δr:              {np.round(pbe_drs, 4)} Å", flush=True)

    # 3. Fit Rung 3 (Tersoff, 5 compact Si-C params) to ONLY low-noise STEM features + beam-etching hierarchy!
    print("\n--- Fitting Rung 3d (Tersoff Low-Noise STEM + Beam Hierarchy; ZERO DFT targets!) ---", flush=True)
    pot = TersoffPotential()
    pos3, sp3, cell3 = make_si3_cell()
    pos2, sp2, cell2 = make_si2_pore_cell()
    free2 = torch.ones(len(pos2), dtype=torch.bool)
    free2[-1] = False
    pos_g, sp_g, cell_g = make_graphene_supercell(5, 5, a_cc=1.4247)

    # Pre-find C-bulk removal energy in Tersoff (fixed C-C backbone -> constant!)
    with torch.no_grad():
        e_g0 = float(pot.energy(pos_g, sp_g, cell_g).item())
        e_g1 = float(pot.energy(pos_g[1:], sp_g[1:], cell_g).item())
        e_rem_c_bulk_ters = e_g1 - e_g0

    def set_params(x):
        with torch.no_grad():
            pot.chi_SiC.data.fill_(float(x[0]))
            pot.lam1_SiC_shift.data.fill_(float(x[1]))
            pot.lam2_SiC_shift.data.fill_(float(x[2]))
            pot.h_Si.data.fill_(float(x[3]))
            pot.log_c_Si_scale.data.fill_(float(x[4]))

    history = []

    def obj(x):
        chi, dl1, dl2, h_si, lcs = x
        if not (0.75 <= chi <= 1.25 and -0.45 <= dl1 <= 0.45 and -0.45 <= dl2 <= 0.45 and -0.95 <= h_si <= -0.15 and -1.5 <= lcs <= 1.5):
            return 1e4
        if (0.5 * (3.4879 + 2.4799) + dl1) <= (0.5 * (2.2119 + 1.7322) + dl2) + 0.35:
            return 1e4
        set_params(x)

        # Feature 1: Stacked 5-shell radial strain chi^2 (inverse-variance weighted by 1/SEM^2!)
        sh = compute_periodic_si3_shells(pot, pos3, sp3, cell3)
        pred_dr = np.array(sh["drs"])
        chi2_strain = float(np.mean(((pred_dr - obs_dr) / obs_sem) ** 2))

        # Feature 2: Time-averaged stationary 3-fold Si train patches RMSD (denoised!)
        rmsd_avg = []
        for it in avg_train:
            rel, _, _ = relax_structure(pot, it["pos"], it["sp"], free_mask=it["free"], max_steps=50, z_kick=1.1)
            d2 = rel[it["free"], :2] - it["pos"][it["free"], :2]
            rmsd_avg.append(float(torch.sqrt((d2 * d2).sum(dim=-1).mean()).item()))
        loss_avg_patch = float(np.mean(rmsd_avg)) / 0.05  # scaled to dimensionless ~O(1)

        # Feature 3: Site-averaged 2-fold edge Si bond length (1.699 ± 0.025 Å)
        rel2, _, _ = relax_structure(pot, pos2, sp2, free_mask=free2, cell=cell2, max_steps=70, z_kick=0.05)
        g2 = measure_si_geometry(rel2, sp2, cell2, 2)
        chi2_edge = ((g2["r_proj_mean_A"] - obs_si2_mean) / (2.0 * obs_si2_sem)) ** 2

        # Feature 4: Noise-free 100 kV beam-etching energy hierarchy from Step 5!
        # Observed: (a) C adj to Si etches 5.4x faster than bulk C -> E_rem(C adj Si) < E_rem(bulk C)
        #           (b) Bulk 3-fold Si survives direct 100 kV knock-on -> E_rem(bulk Si) >= T_max(Si) = 8.58 eV
        rel3 = sh["rel3"]
        with torch.no_grad():
            e3_0 = float(pot.energy(rel3, sp3, cell3).item())
            e_rem_si3 = float(pot.energy(rel3[1:], sp3[1:], cell3).item()) - e3_0
            # Remove one C directly bonded to Si (nearest neighbor to atom 0)
            p3 = rel3.numpy()
            c3 = cell3.numpy()
            diff = p3 - p3[0]
            frac = diff @ np.linalg.inv(c3)
            frac -= np.round(frac)
            d3 = np.linalg.norm(frac @ c3, axis=1)
            c_adj = int(np.argsort(d3)[1])
            keep_c = [k for k in range(len(rel3)) if k != c_adj]
            e_rem_c_adj = float(pot.energy(rel3[keep_c], sp3[keep_c], cell3).item()) - e3_0
        # Soft hinge penalties enforcing the observed physical beam inequalities (ZERO DFT numbers!)
        pen_beam = (
            max(0.0, 8.58 - e_rem_si3) ** 2  # bulk Si above 100 kV T_max(Si)=8.58 eV
            + max(0.0, e_rem_c_adj - (e_rem_c_bulk_ters - 0.5)) ** 2  # C adj Si weaker than bulk C
        )

        total = 0.45 * chi2_strain + 0.35 * loss_avg_patch + 0.20 * chi2_edge + 0.50 * pen_beam
        history.append((total, chi2_strain, loss_avg_patch, chi2_edge, pen_beam, e_rem_si3, e_rem_c_adj))
        if len(history) % 10 == 1:
            print(
                f"  eval {len(history):3d}: tot={total:.3f} (strain_χ²={chi2_strain:.2f}, avg_patch={loss_avg_patch*0.05:.4f}Å, "
                f"edge_χ²={chi2_edge:.2f}, beam_pen={pen_beam:.2f}, E_si3={e_rem_si3:.2f}, E_cadj={e_rem_c_adj:.2f})",
                flush=True,
            )
        return total

    x0 = np.array([0.9776, 0.0, 0.0, -0.59825, 0.0])
    init_simplex = np.tile(x0, (6, 1))
    for i, s in enumerate([0.05, 0.09, 0.09, 0.12, 0.30]):
        init_simplex[i + 1, i] += s

    res = minimize(obj, x0, method="Nelder-Mead", options={"initial_simplex": init_simplex, "maxfev": 65, "xatol": 5e-3, "fatol": 5e-4})
    set_params(res.x)

    # Evaluate final low-noise model vs. init & noisy single-frame fit (R3b)
    def eval_tersoff_full(params_dict: dict, label: str) -> dict:
        p_t = TersoffPotential()
        with torch.no_grad():
            p_t.chi_SiC.data.fill_(float(params_dict["chi_SiC"]))
            p_t.lam1_SiC_shift.data.fill_(float(params_dict["lam1_SiC_shift"]))
            p_t.lam2_SiC_shift.data.fill_(float(params_dict["lam2_SiC_shift"]))
            p_t.h_Si.data.fill_(float(params_dict["h_Si"]))
            p_t.log_c_Si_scale.data.fill_(math.log(float(params_dict["c_Si_scale"])))
        sh = compute_periodic_si3_shells(p_t, pos3, sp3, cell3)
        chi2_s = float(np.mean(((np.array(sh["drs"]) - obs_dr) / obs_sem) ** 2))
        phys = eval_physics_dft_fidelity(p_t)
        ev_avg_tr = eval_patch_set(p_t, avg_train)
        ev_avg_te = eval_patch_set(p_t, avg_test) if avg_test else None
        ev_te3 = eval_patch_set(p_t, test_si3)
        ev_te2 = eval_patch_set(p_t, test_si2)
        print(
            f"\n[{label}]\n"
            f"  5-shell strain χ²={chi2_s:.2f}, Δr={np.round(sh['drs'], 4)}\n"
            f"  3D physics vs PBE (1.763 / 1.613 / z=1.286 / k=35.7): "
            f"r3d={phys['si3_r3d_A']}, r_proj={phys['si3_r_proj_A']}, z={phys['si3_height_A']}, k={phys['si3_k_eV_A2']}\n"
            f"  Denoised static sites RMSD: train={ev_avg_tr['rmsd_mean_A']} Å, test={ev_avg_te['rmsd_mean_A'] if ev_avg_te else 'n/a'} Å\n"
            f"  Raw held-out test RMSD: si3={ev_te3['rmsd_mean_A']} Å (MAE={ev_te3['bond_mae_A']}), si2={ev_te2['rmsd_mean_A']} Å",
            flush=True,
        )
        return {
            "params": params_dict,
            "drs": [round(v, 4) for v in sh["drs"]],
            "strain_chi2": round(chi2_s, 3),
            "physics": phys,
            "denoised_train": ev_avg_tr,
            "denoised_test": ev_avg_te,
            "raw_test_si3": ev_te3,
            "raw_test_si2": ev_te2,
        }

    r3a = eval_tersoff_full(inv["rung3a_tersoff_init"]["params"], "R3a: Tersoff (init)")
    r3b = eval_tersoff_full(inv["rung3b_tersoff_stem_only"]["fit_info"]["params"], "R3b: Tersoff (noisy single-frame STEM fit)")
    r3d = eval_tersoff_full(pot.get_param_dict(), "R3d: Tersoff (LOW-NOISE STEM + beam hierarchy; ZERO DFT targets)")

    payload = {
        "low_noise_targets": {
            "shell_ideal_r_A": [s["shell_ideal_r_A"] for s in stem_shells],
            "obs_dr_A": obs_dr.tolist(),
            "obs_sem_A": obs_sem.tolist(),
            "pbe_dr_A": [round(v, 4) for v in pbe_drs],
            "site_avg_si2_A": obs_si2_mean,
            "site_avg_si2_sem_A": obs_si2_sem,
            "n_time_avg_sites": len(avg_sites),
            "time_avg_sites": [
                {"site_id": s["site_id"], "split": s["split"], "n_frames": s["n_frames"], "jitter_A": s["per_frame_jitter_A"], "sem_A": s["denoised_sem_A"]}
                for s in avg_sites
            ],
        },
        "models": {"R3a_init": r3a, "R3b_noisy_stem": r3b, "R3d_low_noise_stem": r3d},
    }
    (LADDER_DIR / "step6_low_noise.json").write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {LADDER_DIR / 'step6_low_noise.json'}", flush=True)

    # --- 2-Panel Comparison Figure ---
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=160)

    # Panel A: 5-Shell Radial Strain Field Δr(r) — STEM vs PBE vs Tersoff variants
    ax = axes[0]
    rs = [s["shell_ideal_r_A"] for s in stem_shells]
    ax.axhline(0, color="#6b7280", ls="--", lw=0.9)
    ax.errorbar(rs, obs_dr, yerr=obs_sem, fmt="ko-", lw=2.2, ms=6, capsize=4, zorder=6, label="STEM stacked ± SEM (low-noise)")
    ax.plot(rs, pbe_drs, "s--", color="#10b981", lw=2.0, ms=6, label="PBE DFT (3D relaxed, projected)")
    ax.plot(rs, r3a["drs"], "^:", color="#60a5fa", lw=1.8, ms=6, label=f"R3a Tersoff init (χ²={r3a['strain_chi2']:.1f})")
    ax.plot(rs, r3b["drs"], "v-.", color="#f59e0b", lw=1.8, ms=6, label=f"R3b Noisy single-frame fit (χ²={r3b['strain_chi2']:.1f})")
    ax.plot(rs, r3d["drs"], "D-", color="#1d4ed8", lw=2.3, ms=6.5, label=f"R3d Low-noise + beam fit (χ²={r3d['strain_chi2']:.1f})")
    ax.set_xlabel("Ideal graphene shell radius around 3-fold Si (Å)")
    ax.set_ylabel("2D Radial Displacement $\\Delta r$ (Å)")
    ax.set_title("A. Multi-Shell Static Strain Field (Denoised STEM Feature)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.22)

    # Panel B: Recovery of Independent 3D PBE DFT Physics (r_3D, z, k_SiC) — Noisy Fit vs Low-Noise Fit!
    ax = axes[1]
    metrics = ["3D Bond $r_0$\n(PBE: 1.763 Å)", "Buckling $z$\n(PBE: 1.286 Å)", "Stiffness $k_{Si-C}$\n(PBE: 35.7 eV/Å²)"]
    pbe_ref = [1.7626, 1.286, 35.67]

    def pct_err(m_phys):
        return [
            100.0 * abs(m_phys["si3_r3d_A"] - pbe_ref[0]) / pbe_ref[0],
            100.0 * abs(m_phys["si3_height_A"] - pbe_ref[1]) / pbe_ref[1],
            100.0 * abs(m_phys["si3_k_eV_A2"] - pbe_ref[2]) / pbe_ref[2],
        ]

    e_a = pct_err(r3a["physics"])
    e_b = pct_err(r3b["physics"])
    e_d = pct_err(r3d["physics"])
    x = np.arange(len(metrics))
    w = 0.26
    ax.bar(x - w, e_a, width=w, color="#60a5fa", edgecolor="#111827", lw=0.6, label="R3a Tersoff (init)")
    ax.bar(x, e_b, width=w, color="#f59e0b", edgecolor="#111827", lw=0.6, label="R3b Noisy single-frame STEM fit")
    ax.bar(x + w, e_d, width=w, color="#1d4ed8", edgecolor="#111827", lw=0.6, label="R3d Low-noise STEM + beam fit (0 DFT)")
    for xi, va, vb, vd in zip(x, e_a, e_b, e_d):
        ax.text(xi - w, va + 0.8, f"{va:.1f}%", ha="center", va="bottom", fontsize=7.8)
        ax.text(xi, vb + 0.8, f"{vb:.1f}%", ha="center", va="bottom", fontsize=7.8)
        ax.text(xi + w, vd + 0.8, f"{vd:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=9)
    ax.set_ylabel("Error vs. Independent PBE DFT (%)  ← better")
    ax.set_ylim(0, max(e_a + e_b + e_d) * 1.24)
    ax.set_title("B. 3D PBE Physics Recovery: Noisy vs. Low-Noise STEM Features")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, axis="y", alpha=0.22)

    plt.tight_layout()
    out_fig = FIG_DIR / "ladder_step6_low_noise.png"
    plt.savefig(out_fig, bbox_inches="tight")
    print(f"Saved {out_fig}", flush=True)


if __name__ == "__main__":
    main()
