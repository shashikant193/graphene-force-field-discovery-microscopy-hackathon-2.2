"""Step 4: Derive standardized U(r) and F(r) = -dU/dr curves from all working models
and generate the publication-grade summary figures.

Working models included:
  - Rung 3a: Tersoff (literature / DFT-init)
  - Rung 3b: Tersoff (STEM-only inverse fit)
  - Rung 3c: Tersoff (Hybrid STEM + weak DFT anchor)
  - Rung 4 : MACE-OMAT-0 (zero-shot equivariant MLFF)
  - Reference: UrsaDFT-PW PBE DFT (C-C scan + completed 3-fold Si-C scan points)

Bond types:
  1. C-C (uniform graphene stretch)
  2. 3-fold substitutional Si-C (5x5 sheet, constrained stretch, 46 C relaxed)
  3. 2-fold pore-edge Si-C (7x7 hex pore, constrained stretch, surrounding C relaxed)
  4. Si-Si (diatomic dimer stretch in vacuum)

Outputs:
  ladder/step4_curves.json
  results/figures/ladder_tradeoff.png
  results/figures/ladder_Ur_Fr.png
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ase import Atoms
from scipy.interpolate import CubicSpline

from potentials import TersoffPotential, relax_structure
from step2_benchmark import make_graphene_supercell, make_si2_pore_cell, make_si3_cell

ROOT = Path(__file__).resolve().parent.parent
LADDER_DIR = ROOT / "ladder"
FIG_DIR = ROOT / "results" / "figures"
MACE_MODEL = Path("/home/Ubuntu/UrsaMLFF/mlff_model_finetuning/MACE/foundation_models/mace-omat-0-medium.model")
HA_EV = 27.211386245988


def load_tersoff_from_params(params: dict) -> TersoffPotential:
    pot = TersoffPotential()
    with torch.no_grad():
        pot.chi_SiC.data.fill_(float(params["chi_SiC"]))
        pot.lam1_SiC_shift.data.fill_(float(params["lam1_SiC_shift"]))
        pot.lam2_SiC_shift.data.fill_(float(params["lam2_SiC_shift"]))
        pot.h_Si.data.fill_(float(params["h_Si"]))
        pot.log_c_Si_scale.data.fill_(math.log(float(params["c_Si_scale"])))
    return pot


def fit_curve_stats(r_arr: np.ndarray, u_arr: np.ndarray, window_A: float = 0.08) -> dict:
    r = np.asarray(r_arr, dtype=np.float64)
    u = np.asarray(u_arr, dtype=np.float64)
    u = u - u.min()
    r_min = r[np.argmin(u)]
    inner = np.abs(r - r_min) <= window_A
    if inner.sum() < 3:
        idx = np.argsort(np.abs(r - r_min))[:4]
        inner = np.zeros_like(r, dtype=bool)
        inner[idx] = True
    coef = np.polyfit(r[inner], u[inner], 2)
    r0 = float(-coef[1] / (2.0 * coef[0]))
    k = float(2.0 * coef[0])
    # Smooth cubic spline for F(r) = -dU/dr
    order = np.argsort(r)
    cs = CubicSpline(r[order], u[order])
    r_grid = np.linspace(r.min(), r.max(), 60)
    u_grid = cs(r_grid)
    u_grid -= u_grid.min()
    f_grid = -cs(r_grid, 1)
    return {
        "r_A": r[order].tolist(),
        "U_eV": u[order].tolist(),
        "r_grid_A": r_grid.tolist(),
        "U_grid_eV": u_grid.tolist(),
        "F_grid_eV_A": f_grid.tolist(),
        "r0_A": round(r0, 4),
        "k_eV_A2": round(k, 2),
    }


def scan_tersoff_curves(pot: TersoffPotential) -> dict:
    # 1. C-C uniform graphene stretch (1.32 - 1.68 Å)
    pos_g, sp_g, cell_g = make_graphene_supercell(3, 3, a_cc=1.4247)
    n_bonds_g = len(pos_g) * 3 // 2
    rs_cc = np.linspace(1.32, 1.68, 15)
    es_cc = []
    for rb in rs_cc:
        s = rb / 1.4247
        with torch.no_grad():
            es_cc.append(float(pot.energy(pos_g * s, sp_g, cell_g * s).item()) / n_bonds_g)
    cc = fit_curve_stats(rs_cc, es_cc, window_A=0.06)

    # 2. 3-fold Si-C constrained stretch (5x5 periodic sheet)
    pos3, sp3, cell3 = make_si3_cell()
    free3 = torch.ones(len(pos3), dtype=torch.bool)
    free3[-1] = False
    rel3, _, _ = relax_structure(pot, pos3, sp3, free_mask=free3, cell=cell3, max_steps=160, z_kick=1.0)
    si_i = int(torch.where(sp3 == 1)[0][0].item())
    p3 = rel3.numpy()
    c3 = cell3.numpy()
    inv_c3 = np.linalg.inv(c3)
    diff = p3 - p3[si_i]
    frac = diff @ inv_c3
    frac -= np.round(frac)
    dv = frac @ c3
    d3 = np.linalg.norm(dv, axis=1)
    nbrs3 = [int(k) for k in np.argsort(d3) if k != si_i][:3]
    r0_3 = float(np.mean(d3[nbrs3]))
    free_s3 = torch.ones(len(pos3), dtype=torch.bool)
    free_s3[si_i] = False
    for nb in nbrs3:
        free_s3[nb] = False
    scales = [0.94, 0.96, 0.98, 1.00, 1.02, 1.04, 1.08, 1.12, 1.16]
    rs_3, es_3 = [], []
    for sc in scales:
        p_in = rel3.clone()
        for nb in nbrs3:
            p_in[nb] = rel3[nb] + (sc - 1.0) * torch.tensor(dv[nb], dtype=torch.float64)
        _, e_sc, _ = relax_structure(pot, p_in, sp3, free_mask=free_s3, cell=cell3, max_steps=90)
        rs_3.append(r0_3 * sc)
        es_3.append(e_sc / 3.0)
    si3 = fit_curve_stats(rs_3, es_3, window_A=0.08)

    # 3. 2-fold pore-edge Si-C constrained stretch (7x7 hex pore)
    pos2, sp2, cell2 = make_si2_pore_cell()
    free2 = torch.ones(len(pos2), dtype=torch.bool)
    free2[-1] = False
    rel2, _, _ = relax_structure(pot, pos2, sp2, free_mask=free2, cell=cell2, max_steps=160, z_kick=0.2)
    si2_i = int(torch.where(sp2 == 1)[0][0].item())
    p2 = rel2.numpy()
    c2 = cell2.numpy()
    inv_c2 = np.linalg.inv(c2)
    diff2 = p2 - p2[si2_i]
    frac2 = diff2 @ inv_c2
    frac2 -= np.round(frac2)
    dv2 = frac2 @ c2
    d2 = np.linalg.norm(dv2, axis=1)
    nbrs2 = [int(k) for k in np.argsort(d2) if k != si2_i][:2]
    r0_2 = float(np.mean(d2[nbrs2]))
    free_s2 = torch.ones(len(pos2), dtype=torch.bool)
    free_s2[si2_i] = False
    for nb in nbrs2:
        free_s2[nb] = False
    rs_2, es_2 = [], []
    for sc in scales:
        p_in = rel2.clone()
        for nb in nbrs2:
            p_in[nb] = rel2[nb] + (sc - 1.0) * torch.tensor(dv2[nb], dtype=torch.float64)
        _, e_sc, _ = relax_structure(pot, p_in, sp2, free_mask=free_s2, cell=cell2, max_steps=90)
        rs_2.append(r0_2 * sc)
        es_2.append(e_sc / 2.0)
    si2 = fit_curve_stats(rs_2, es_2, window_A=0.08)

    # 4. Si-Si diatomic bond stretch in vacuum (2.00 - 2.65 Å, inside Tersoff cutoff R_Si=2.70 Å)
    rs_sisi = np.linspace(2.00, 2.65, 16)
    es_sisi = []
    sp_d = torch.tensor([1, 1], dtype=torch.long)
    for r_d in rs_sisi:
        p_d = torch.tensor([[0.0, 0.0, 0.0], [float(r_d), 0.0, 0.0]], dtype=torch.float64)
        with torch.no_grad():
            es_sisi.append(float(pot.energy(p_d, sp_d, None).item()))
    sisi = fit_curve_stats(rs_sisi, es_sisi, window_A=0.10)

    return {"cc": cc, "si3": si3, "si2_edge": si2, "sisi": sisi}


def scan_mace_sisi() -> dict:
    from mace.calculators import MACECalculator

    calc = MACECalculator(model_paths=[str(MACE_MODEL)], device="cpu", default_dtype="float64")
    rs = np.linspace(2.00, 2.65, 16)
    es = []
    for r_d in rs:
        atoms = Atoms("Si2", positions=[[0.0, 0.0, 0.0], [float(r_d), 0.0, 0.0]], pbc=False)
        atoms.calc = calc
        es.append(float(atoms.get_potential_energy()))
    return fit_curve_stats(rs, es, window_A=0.10)


def load_pbe_si3_points() -> dict | None:
    scan_dir = ROOT / "dft" / "si3_scan"
    eq_path = scan_dir / "equilibrium.json"
    if not eq_path.exists():
        return None
    eq = json.loads(eq_path.read_text())
    rows = []
    for case in sorted(scan_dir.glob("s_*")):
        res_p = case / "ursadft_results.json"
        if not res_p.exists():
            continue
        data = json.loads(res_p.read_text())
        fe = data.get("free_energy")
        if fe is None:
            fe = data.get("final", {}).get("free_energy")
        if fe is None:
            continue
        sc = float(case.name.split("_")[1])
        # s_1.00 is the converged si3_relax equilibrium (identical to 8e-8 Ha); include s_0.96..s_1.10
        rows.append((sc * eq["bond_A"], sc * eq["projected_A"], fe * HA_EV))
    if len(rows) < 4:
        return None
    r = np.array([x[0] for x in rows])
    e = np.array([x[2] for x in rows])
    u = (e - e.min()) / 3.0
    return fit_curve_stats(r, u, window_A=0.08)


def make_tradeoff_figure(bench: dict, inv: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.6), dpi=160)

    # --- Panel A: Graphene 2D Shear Rigidity G_2D across Rungs 1-4 ---
    ax = axes[0, 0]
    labels_a = ["Rung 1\nPair Morse", "Rung 2\nEAM (iso.)", "Rung 3\nTersoff", "Rung 4\nMACE-OMAT-0"]
    g_vals = [
        bench["rung1_morse"]["stability"]["shear_G2D_Nm"],
        bench["rung2_eam"]["stability"]["shear_G2D_Nm"],
        bench["rung3_tersoff_init"]["stability"]["shear_G2D_Nm"],
        bench["rung4_mace"]["stability"]["shear_G2D_Nm"],
    ]
    colors_a = ["#ef4444", "#f97316", "#2563eb", "#10b981"]
    bars = ax.bar(labels_a, g_vals, color=colors_a, width=0.58, edgecolor="#111827", linewidth=0.8)
    ax.axhline(140.0, color="#111827", ls="--", lw=1.4, label="Exp. / DFT graphene (~140 N/m)")
    for b, v in zip(bars, g_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 5, f"{v:.1f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("2D Shear Modulus $G_{2D}$ (N/m)")
    ax.set_ylim(0, 195)
    ax.set_title("A. Physical Stability Across the Model Ladder")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.text(0.5, 78, "Floppy honeycomb\n(no angular bonding)", ha="center", fontsize=8.5, color="#b91c1c",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fee2e2", edgecolor="#ef4444", alpha=0.85))

    # --- Panel B: Held-Out Test STEM Defect Patch RMSD ---
    ax = axes[0, 1]
    models_b = [
        ("R1 Morse\n(init)", inv["rung1_morse_init"]["test_si3"]["rmsd_mean_A"], inv["rung1_morse_init"]["test_si2"]["rmsd_mean_A"]),
        ("R1 Morse\n(STEM fit)", inv["rung1_morse_stem_fit"]["test_si3"]["rmsd_mean_A"], inv["rung1_morse_stem_fit"]["test_si2"]["rmsd_mean_A"]),
        ("R2 EAM\n(init)", bench["rung2_eam"]["stem_patches"]["si3"]["core_rmsd_mean_A"], bench["rung2_eam"]["stem_patches"]["si2_edge"]["core_rmsd_mean_A"]),
        ("R3 Tersoff\n(init)", inv["rung3a_tersoff_init"]["test_si3"]["rmsd_mean_A"], inv["rung3a_tersoff_init"]["test_si2"]["rmsd_mean_A"]),
        ("R3 Tersoff\n(STEM fit)", inv["rung3b_tersoff_stem_only"]["test_si3"]["rmsd_mean_A"], inv["rung3b_tersoff_stem_only"]["test_si2"]["rmsd_mean_A"]),
        ("R3 Tersoff\n(Hybrid)", inv["rung3c_tersoff_hybrid"]["test_si3"]["rmsd_mean_A"], inv["rung3c_tersoff_hybrid"]["test_si2"]["rmsd_mean_A"]),
        ("R4 MACE\n(0-shot)", bench["rung4_mace"]["stem_patches"]["si3"]["core_rmsd_mean_A"], bench["rung4_mace"]["stem_patches"]["si2_edge"]["core_rmsd_mean_A"]),
    ]
    x = np.arange(len(models_b))
    w = 0.36
    ax.bar(x - w / 2, [m[1] for m in models_b], width=w, color="#2563eb", label="Held-out 3-fold Si")
    ax.bar(x + w / 2, [m[2] for m in models_b], width=w, color="#f59e0b", label="Held-out 2-fold edge Si")
    ax.axhline(0.075, color="#10b981", ls="--", lw=1.4, label="Bulk C localization floor (~0.075 Å)")
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in models_b], fontsize=8)
    ax.set_ylabel("2D Core Relaxation RMSD (Å)")
    ax.set_title("B. Held-Out Real STEM Defect Patch Accuracy")
    ax.legend(fontsize=8, loc="upper right")

    # --- Panel C: MACE-OMAT-0 MLFF Fine-Tuning Stress Test on 50 Frames ---
    ax = axes[1, 0]
    lc = inv["rung4_mace_stress_test"]["learning_curve"]
    epochs = [pt["epoch"] for pt in lc]
    tr_f = [pt["train_force_rms_eV_A"] for pt in lc]
    k_cc = [pt["k_CC_eV_A2"] for pt in lc]
    te_rmsd = [pt["test_relaxed_rmsd_A"] for pt in lc]

    l1 = ax.plot(epochs, tr_f, "o-", color="#2563eb", lw=2.2, label="Train STEM force RMS (eV/Å)")
    ax.set_xlabel("Fine-tuning epochs on 50-frame static STEM patches (readout: 2,192 / 9.06M params)")
    ax.set_ylabel("Train STEM Force Residual (eV/Å)", color="#2563eb")
    ax.tick_params(axis="y", labelcolor="#2563eb")

    ax2 = ax.twinx()
    l2 = ax2.plot(epochs, k_cc, "s--", color="#dc2626", lw=2.2, label="Graphene $k_{C-C}$ (eV/Å²)")
    ax2.axhline(45.97, color="#dc2626", ls=":", lw=1.2, alpha=0.6, label="PBE DFT $k_{C-C}$ (46.0 eV/Å²)")
    ax2.set_ylabel("Graphene Stretch Stiffness $k_{C-C}$ (eV/Å²)", color="#dc2626")
    ax2.tick_params(axis="y", labelcolor="#dc2626")

    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8.5, loc="center right")
    ax.set_title("C. Rung 4 (MACE MLFF) Stress Test: Overfitting 50 Noisy Frames")

    # --- Panel D: Expressiveness vs. Data-Identifiability Frontier ---
    # Composite physical error (%) combines graphene shear error |G2D - 140|/140,
    # C-C stiffness error |k_CC - 46|/46, and 3D Si geometry error (normalized by 0.5 Å)
    ax = axes[1, 1]
    def phys_err_pct(g2d, k_cc_v, dft_rmse):
        e_g = abs(g2d - 140.0) / 140.0
        e_k = abs(k_cc_v - 45.97) / 45.97
        e_d = dft_rmse / 0.50
        return 100.0 * (e_g + e_k + e_d) / 3.0

    # (label, held-out STEM RMSD, composite physical error %, n_params, color, text offset)
    pts_d = [
        ("R1 Morse\n(STEM fit)",
         0.5 * (inv["rung1_morse_stem_fit"]["test_si3"]["rmsd_mean_A"] + inv["rung1_morse_stem_fit"]["test_si2"]["rmsd_mean_A"]),
         phys_err_pct(0.4, 44.83, inv["rung1_morse_stem_fit"]["physics"]["dft_geom_rmse_A"]),
         9, "#ef4444", (-55, -24)),
        ("R2 EAM\n(init)",
         0.5 * (bench["rung2_eam"]["stem_patches"]["si3"]["core_rmsd_mean_A"] + bench["rung2_eam"]["stem_patches"]["si2_edge"]["core_rmsd_mean_A"]),
         phys_err_pct(0.3, 42.07, 0.75),
         14, "#f97316", (-30, -28)),
        ("R3a Tersoff\n(init)",
         0.5 * (inv["rung3a_tersoff_init"]["test_si3"]["rmsd_mean_A"] + inv["rung3a_tersoff_init"]["test_si2"]["rmsd_mean_A"]),
         phys_err_pct(166.4, 41.07, inv["rung3a_tersoff_init"]["physics"]["dft_geom_rmse_A"]),
         15, "#60a5fa", (52, 30)),
        ("R3b Tersoff\n(STEM fit)",
         0.5 * (inv["rung3b_tersoff_stem_only"]["test_si3"]["rmsd_mean_A"] + inv["rung3b_tersoff_stem_only"]["test_si2"]["rmsd_mean_A"]),
         phys_err_pct(166.4, 41.07, inv["rung3b_tersoff_stem_only"]["physics"]["dft_geom_rmse_A"]),
         15, "#f59e0b", (72, 2)),
        ("R3c Tersoff\n(Hybrid)",
         0.5 * (inv["rung3c_tersoff_hybrid"]["test_si3"]["rmsd_mean_A"] + inv["rung3c_tersoff_hybrid"]["test_si2"]["rmsd_mean_A"]),
         phys_err_pct(166.4, 41.07, inv["rung3c_tersoff_hybrid"]["physics"]["dft_geom_rmse_A"]),
         15, "#1d4ed8", (72, -26)),
        ("R4 MACE\n(0-shot)",
         0.5 * (bench["rung4_mace"]["stem_patches"]["si3"]["core_rmsd_mean_A"] + bench["rung4_mace"]["stem_patches"]["si2_edge"]["core_rmsd_mean_A"]),
         phys_err_pct(136.1, 51.13, 0.025),
         9_063_204, "#10b981", (36, -6)),
        ("R4 MACE\n(50-fr FT)",
         te_rmsd[-1],
         phys_err_pct(105.0, lc[-1]["k_CC_eV_A2"], 0.18),
         9_063_204, "#6ee7b7", (-26, -54)),
    ]
    for name, stem_err, p_err, npar, col, (dx, dy) in pts_d:
        sz = 55 + 42 * math.log10(max(npar, 2))
        ax.scatter([stem_err], [p_err], s=sz, color=col, edgecolor="#111827", lw=1.0, zorder=4)
        ax.annotate(
            name,
            (stem_err, p_err),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8,
            arrowprops=dict(arrowstyle="-", color="#6b7280", lw=0.7, shrinkA=0, shrinkB=5),
        )
    # Arrow showing MACE drift from 0-shot -> 50-frame fine-tuning
    ax.annotate(
        "",
        xy=(pts_d[-1][1], pts_d[-1][2]),
        xytext=(pts_d[-2][1], pts_d[-2][2]),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.6, ls="--", shrinkA=9, shrinkB=9),
    )
    ax.set_xlim(0.08, 1.32)
    ax.set_ylim(0, 95)
    ax.set_xlabel("Held-Out STEM Si Patch RMSD (Å)  ← better STEM fit")
    ax.set_ylabel("Composite Physical Error (%)  ← better DFT physics")
    ax.set_title("D. Physical Fidelity vs. Static-STEM Identifiability Frontier")
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    out_fig = FIG_DIR / "ladder_tradeoff.png"
    plt.savefig(out_fig, bbox_inches="tight")
    print(f"Saved {out_fig}", flush=True)


def make_ur_fr_figure(curves: dict, pbe_cc: dict, pbe_si3: dict | None, mace_json: dict) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 7.6), dpi=160)
    styles = [
        ("tersoff_init", "R3a Tersoff (init)", "#60a5fa", "--", 1.7),
        ("tersoff_stem_only", "R3b Tersoff (STEM fit)", "#f59e0b", "-.", 1.9),
        ("tersoff_hybrid", "R3c Tersoff (Hybrid)", "#1d4ed8", "-", 2.3),
    ]

    # Column 0: C-C
    ax_u, ax_f = axes[0, 0], axes[1, 0]
    c_t = curves["tersoff_hybrid"]["cc"]
    ax_u.plot(c_t["r_grid_A"], c_t["U_grid_eV"], "-", color="#1d4ed8", lw=2.2, label=f"R3 Tersoff (k={c_t['k_eV_A2']:.1f})")
    ax_f.plot(c_t["r_grid_A"], c_t["F_grid_eV_A"], "-", color="#1d4ed8", lw=2.2)
    # MACE C-C
    m_cc = fit_curve_stats(mace_json["cc"]["bond_A"], mace_json["cc"]["U_eV"], window_A=0.06)
    ax_u.plot(m_cc["r_grid_A"], m_cc["U_grid_eV"], "-", color="#10b981", lw=2.2, label=f"R4 MACE (k={m_cc['k_eV_A2']:.1f})")
    ax_f.plot(m_cc["r_grid_A"], m_cc["F_grid_eV_A"], "-", color="#10b981", lw=2.2)
    # PBE C-C
    p_cc = fit_curve_stats(pbe_cc["bond_A"], pbe_cc["U_eV_per_bond"], window_A=0.06)
    ax_u.scatter(p_cc["r_A"], p_cc["U_eV"], color="#111827", s=26, zorder=5, label=f"PBE DFT (k={pbe_cc['quadratic']['k_eV_per_A2']:.1f})")
    ax_f.plot(p_cc["r_grid_A"], p_cc["F_grid_eV_A"], ":", color="#111827", lw=1.8, label="PBE DFT")
    # Naive Boltzmann inversion parabola (k = 3.25 eV/Å²)
    r_b = np.linspace(1.32, 1.68, 60)
    ax_u.plot(r_b, 0.5 * 3.25 * (r_b - 1.42) ** 2, ":", color="#ef4444", lw=2.0, label="R0 Boltzmann (k=3.25!)")
    ax_f.plot(r_b, -3.25 * (r_b - 1.42), ":", color="#ef4444", lw=2.0)
    ax_u.set_title("C–C (Graphene Stretch)")
    ax_u.set_ylabel("$U(r)$ (eV / bond)")
    ax_f.set_ylabel("$F(r) = -dU/dr$ (eV / Å)")
    ax_f.set_xlabel("Bond length $r$ (Å)")
    ax_u.legend(fontsize=7.5, loc="upper center")
    ax_f.axhline(0, color="#6b7280", lw=0.8, ls="--")

    # Column 1: 3-fold Si-C
    ax_u, ax_f = axes[0, 1], axes[1, 1]
    for key, lbl, col, ls, lw in styles:
        c = curves[key]["si3"]
        ax_u.plot(c["r_grid_A"], c["U_grid_eV"], ls=ls, color=col, lw=lw, label=f"{lbl} (k={c['k_eV_A2']:.1f})")
        ax_f.plot(c["r_grid_A"], c["F_grid_eV_A"], ls=ls, color=col, lw=lw)
    m_si3 = fit_curve_stats(mace_json["threefold"]["bond_A"], mace_json["threefold"]["U_eV"], window_A=0.06)
    ax_u.plot(m_si3["r_grid_A"], m_si3["U_grid_eV"], "-", color="#10b981", lw=2.2, label=f"R4 MACE (k={mace_json['threefold']['k_eV_per_A2']:.1f})")
    ax_f.plot(m_si3["r_grid_A"], m_si3["F_grid_eV_A"], "-", color="#10b981", lw=2.2)
    if pbe_si3 is not None:
        ax_u.scatter(pbe_si3["r_A"], pbe_si3["U_eV"], color="#111827", s=34, zorder=6, label=f"PBE DFT (n={len(pbe_si3['r_A'])}, k={pbe_si3['k_eV_A2']:.1f})")
        ax_f.plot(pbe_si3["r_grid_A"], pbe_si3["F_grid_eV_A"], ":", color="#111827", lw=1.8)
    ax_u.set_title("3-Fold Bulk Si–C (3D Buckled)")
    ax_f.set_xlabel("3D Si–C bond length $r$ (Å)")
    ax_u.legend(fontsize=7.3, loc="upper left")
    ax_f.axhline(0, color="#6b7280", lw=0.8, ls="--")

    # Column 2: 2-fold edge Si-C
    ax_u, ax_f = axes[0, 2], axes[1, 2]
    for key, lbl, col, ls, lw in styles:
        c = curves[key]["si2_edge"]
        ax_u.plot(c["r_grid_A"], c["U_grid_eV"], ls=ls, color=col, lw=lw, label=f"{lbl} (k={c['k_eV_A2']:.1f})")
        ax_f.plot(c["r_grid_A"], c["F_grid_eV_A"], ls=ls, color=col, lw=lw)
    m_si2 = fit_curve_stats(mace_json["edge"]["bond_A"], mace_json["edge"]["U_eV"], window_A=0.06)
    ax_u.plot(m_si2["r_grid_A"], m_si2["U_grid_eV"], "-", color="#10b981", lw=2.2, label=f"R4 MACE (k={mace_json['edge']['k_eV_per_A2']:.1f})")
    ax_f.plot(m_si2["r_grid_A"], m_si2["F_grid_eV_A"], "-", color="#10b981", lw=2.2)
    ax_u.set_title("2-Fold Pore-Edge Si–C")
    ax_f.set_xlabel("Si–C bond length $r$ (Å)")
    ax_u.legend(fontsize=7.3, loc="upper left")
    ax_f.axhline(0, color="#6b7280", lw=0.8, ls="--")

    # Column 3: Si-Si dimer
    ax_u, ax_f = axes[0, 3], axes[1, 3]
    c_ss = curves["tersoff_hybrid"]["sisi"]
    ax_u.plot(c_ss["r_grid_A"], c_ss["U_grid_eV"], "-", color="#1d4ed8", lw=2.2, label=f"R3 Tersoff (r₀={c_ss['r0_A']:.2f}, k={c_ss['k_eV_A2']:.1f})")
    ax_f.plot(c_ss["r_grid_A"], c_ss["F_grid_eV_A"], "-", color="#1d4ed8", lw=2.2)
    m_ss = curves["mace_sisi"]
    ax_u.plot(m_ss["r_grid_A"], m_ss["U_grid_eV"], "-", color="#10b981", lw=2.2, label=f"R4 MACE (r₀={m_ss['r0_A']:.2f}, k={m_ss['k_eV_A2']:.1f})")
    ax_f.plot(m_ss["r_grid_A"], m_ss["F_grid_eV_A"], "-", color="#10b981", lw=2.2)
    ax_u.set_title("Si–Si (Diatomic Stretch)")
    ax_f.set_xlabel("Si–Si distance $r$ (Å)")
    ax_u.legend(fontsize=7.5, loc="upper right")
    ax_f.axhline(0, color="#6b7280", lw=0.8, ls="--")

    for ax in axes.ravel():
        ax.grid(True, alpha=0.22)

    plt.tight_layout()
    out_fig = FIG_DIR / "ladder_Ur_Fr.png"
    plt.savefig(out_fig, bbox_inches="tight")
    print(f"Saved {out_fig}", flush=True)


def main():
    bench = json.loads((LADDER_DIR / "step2_benchmark.json").read_text())
    inv = json.loads((LADDER_DIR / "step3_inverse.json").read_text())
    pbe_cc = json.loads((ROOT / "dft" / "cc_scan" / "curve.json").read_text())
    mace_json = json.loads((ROOT / "mlip" / "mace_curves.json").read_text())
    pbe_si3 = load_pbe_si3_points()
    if pbe_si3:
        print(f"Loaded {len(pbe_si3['r_A'])} converged PBE si3_scan points: r0={pbe_si3['r0_A']} Å, k={pbe_si3['k_eV_A2']} eV/Å²", flush=True)

    curves = {}
    for key, pdict in [
        ("tersoff_init", inv["rung3a_tersoff_init"]["params"]),
        ("tersoff_stem_only", inv["rung3b_tersoff_stem_only"]["fit_info"]["params"]),
        ("tersoff_hybrid", inv["rung3c_tersoff_hybrid"]["fit_info"]["params"]),
    ]:
        print(f"Scanning U(r) & F(r) for {key}...", flush=True)
        pot = load_tersoff_from_params(pdict)
        curves[key] = scan_tersoff_curves(pot)

    print("Scanning MACE-OMAT-0 Si-Si dimer curve...", flush=True)
    curves["mace_sisi"] = scan_mace_sisi()
    if pbe_si3:
        curves["pbe_si3_partial"] = pbe_si3

    (LADDER_DIR / "step4_curves.json").write_text(json.dumps(curves, indent=2))
    print(f"Saved {LADDER_DIR / 'step4_curves.json'}", flush=True)

    make_tradeoff_figure(bench, inv)
    make_ur_fr_figure(curves, pbe_cc, pbe_si3, mace_json)


if __name__ == "__main__":
    main()
