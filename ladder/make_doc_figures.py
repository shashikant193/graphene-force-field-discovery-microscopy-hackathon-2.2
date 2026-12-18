"""Generate 2 ultra-clean, simple-to-understand figures for the summary document."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LADDER_DIR = ROOT / "ladder"
FIG_DIR = ROOT / "results" / "figures"
sys.path.insert(0, str(LADDER_DIR))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
})


def make_fig1():
    bench = json.loads((LADDER_DIR / "step2_benchmark.json").read_text())
    inv = json.loads((LADDER_DIR / "step3_inverse.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3), dpi=180)

    # Panel A: Held-out STEM defect RMSD across the 4-rung model ladder
    labels = [
        "Rung 1\nPair Morse\n(9 params)",
        "Rung 2\nIsotropic EAM\n(14 params)",
        "Rung 3\nTersoff (fit)\n(5 Si–C params)",
        "Rung 4\nMACE (0-shot)\n(9.06M params)",
    ]
    si3_vals = [
        inv["rung1_morse_init"]["test_si3"]["rmsd_mean_A"],
        bench["rung2_eam"]["stem_patches"]["si3"]["core_rmsd_mean_A"],
        inv["rung3b_tersoff_stem_only"]["test_si3"]["rmsd_mean_A"],
        bench["rung4_mace"]["stem_patches"]["si3"]["core_rmsd_mean_A"],
    ]
    si2_vals = [
        inv["rung1_morse_init"]["test_si2"]["rmsd_mean_A"],
        bench["rung2_eam"]["stem_patches"]["si2_edge"]["core_rmsd_mean_A"],
        inv["rung3b_tersoff_stem_only"]["test_si2"]["rmsd_mean_A"],
        bench["rung4_mace"]["stem_patches"]["si2_edge"]["core_rmsd_mean_A"],
    ]

    x = np.arange(len(labels))
    w = 0.34
    b1 = ax1.bar(x - w / 2, si3_vals, w, color="#0d7c7b", edgecolor="#0f172a", lw=0.7, label="Held-out 3-fold bulk Si")
    b2 = ax1.bar(x + w / 2, si2_vals, w, color="#d97706", edgecolor="#0f172a", lw=0.7, label="Held-out 2-fold edge Si")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1e293b")

    ax1.axhline(0.075, color="#15803d", ls="--", lw=1.3, label="Bulk C noise floor (0.075 Å)")
    ax1.text(0.5, 1.44, "No bond angles\n($G_{2D} \\approx 0.3$ N/m)", ha="center", fontsize=8.4, color="#991b1b")
    ax1.annotate(
        "Best fit on 50 frames\n($G_{2D} = 166$ N/m)",
        xy=(2.0, 0.30), xytext=(2.2, 0.68), ha="center", fontsize=8.4, color="#1e3a8a",
        arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.0),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.6)
    ax1.set_ylabel("Held-Out 2D Error, RMSD (Å)", fontsize=9.5)
    ax1.set_ylim(0, 1.68)
    ax1.set_title("A. Error on Unseen Si Defects", fontsize=10.5, fontweight="bold", pad=8)
    ax1.legend(fontsize=8.0, loc="upper right", framealpha=0.95)
    ax1.grid(True, axis="y", alpha=0.22)

    # Panel B: Overfitting / noise-softening when fine-tuning 9M-param MACE on 50 static STEM frames
    lc = inv["rung4_mace_stress_test"]["learning_curve"]
    epochs = [pt["epoch"] for pt in lc]
    k_cc = [pt["k_CC_eV_A2"] for pt in lc]
    rmsd = [pt["test_relaxed_rmsd_A"] for pt in lc]

    ax2.plot(epochs, k_cc, "o-", color="#b91c1c", lw=2.2, ms=6.0, label="Fine-tuned MACE $k_{C-C}$")
    ax2.axhline(46.0, color="#0f766e", ls="--", lw=1.5, label="PBE DFT reference (46.0 eV/Å²)")

    ax2.annotate(
        f"Start: {k_cc[0]:.1f} eV/Å²\n(test RMSD {rmsd[0]:.3f} Å)",
        xy=(epochs[0], k_cc[0]), xytext=(1.4, 49.0), fontsize=8.3, color="#1e293b",
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0),
    )
    ax2.annotate(
        f"Epoch 20: {k_cc[-1]:.1f} eV/Å² (−26%)\n(test RMSD {rmsd[-1]:.3f} Å)",
        xy=(epochs[-1], k_cc[-1]), xytext=(5.5, 34.0), fontsize=8.3, color="#991b1b",
        arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.0),
    )

    ax2.set_xlabel("Fine-Tuning Epochs on 50 STEM Frames (2,192 Readout Weights)", fontsize=9.2)
    ax2.set_ylabel("Graphene C–C Bond Stiffness (eV/Å²)", fontsize=9.5)
    ax2.set_xticks([0, 5, 10, 15, 20])
    ax2.set_xlim(-0.8, 21.2)
    ax2.set_ylim(31.5, 53.0)
    ax2.set_title("B. Fine-Tuning MACE on 50 Noisy Frames", fontsize=10.5, fontweight="bold", pad=8)
    ax2.legend(fontsize=8.0, loc="upper right", framealpha=0.95)
    ax2.grid(True, alpha=0.22)

    plt.tight_layout(w_pad=2.4)
    out = FIG_DIR / "doc_fig1_model_tradeoff.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


def make_fig2():
    from step4_curves import fit_curve_stats, load_pbe_si3_points
    curves = json.loads((LADDER_DIR / "step4_curves.json").read_text())
    pbe_cc = json.loads((ROOT / "dft" / "cc_scan" / "curve.json").read_text())
    mace_json = json.loads((ROOT / "mlip" / "mace_curves.json").read_text())
    pbe_si3 = curves.get("pbe_si3") or load_pbe_si3_points()

    fig, axes = plt.subplots(2, 2, figsize=(11.4, 5.8), dpi=180)

    # --- Left Column: C-C Graphene Stretch ---
    ax_u, ax_f = axes[0, 0], axes[1, 0]
    c_t = curves["tersoff_hybrid"]["cc"]
    m_cc = fit_curve_stats(mace_json["cc"]["bond_A"], mace_json["cc"]["U_eV"], window_A=0.06)
    p_cc = fit_curve_stats(pbe_cc["bond_A"], pbe_cc["U_eV_per_bond"], window_A=0.06)
    r_b = np.linspace(1.32, 1.68, 80)

    ax_u.plot(c_t["r_grid_A"], c_t["U_grid_eV"], "-", color="#1e40af", lw=2.3, label=f"Tersoff Hybrid (k = {c_t['k_eV_A2']:.1f} eV/Å²)")
    ax_u.plot(m_cc["r_grid_A"], m_cc["U_grid_eV"], "-", color="#15803d", lw=2.3, label=f"MACE-OMAT-0 (k = {m_cc['k_eV_A2']:.1f} eV/Å²)")
    ax_u.scatter(p_cc["r_A"], p_cc["U_eV"], color="#111827", s=34, zorder=6, label=f"PBE DFT reference (k = {pbe_cc['quadratic']['k_eV_per_A2']:.1f} eV/Å²)")
    ax_u.plot(r_b, 0.5 * 3.25 * (r_b - 1.42) ** 2, ":", color="#c0392b", lw=2.2, label="Naive Boltzmann trap (k = 3.25, 14× soft)")

    ax_f.plot(c_t["r_grid_A"], c_t["F_grid_eV_A"], "-", color="#1e40af", lw=2.3)
    ax_f.plot(m_cc["r_grid_A"], m_cc["F_grid_eV_A"], "-", color="#15803d", lw=2.3)
    ax_f.plot(p_cc["r_grid_A"], p_cc["F_grid_eV_A"], ":", color="#111827", lw=2.0, label="PBE DFT force")
    ax_f.plot(r_b, -3.25 * (r_b - 1.42), ":", color="#c0392b", lw=2.2)
    ax_f.axhline(0, color="#64748b", lw=0.8, ls="--")

    ax_u.set_title("Graphene C–C Bond ($r_0 = 1.425$ Å)", fontsize=10.8, fontweight="bold", pad=8)
    ax_u.set_ylabel("Potential Energy $U(r)$ (eV / bond)", fontsize=9.2)
    ax_f.set_ylabel("Restoring Force $F(r) = -dU/dr$ (eV/Å)", fontsize=9.2)
    ax_f.set_xlabel("C–C Bond Length $r$ (Å)", fontsize=9.2)
    ax_u.set_ylim(-0.04, 1.15)
    ax_u.legend(fontsize=8.0, loc="upper center", framealpha=0.95)

    # --- Right Column: 3-Fold Buckled Si-C ---
    ax_u, ax_f = axes[0, 1], axes[1, 1]
    c_si = curves["tersoff_hybrid"]["si3"]
    m_si = fit_curve_stats(mace_json["threefold"]["bond_A"], mace_json["threefold"]["U_eV"], window_A=0.06)

    ax_u.plot(c_si["r_grid_A"], c_si["U_grid_eV"], "-", color="#1e40af", lw=2.3, label=f"Tersoff Hybrid (k = {c_si['k_eV_A2']:.1f} eV/Å²)")
    ax_u.plot(m_si["r_grid_A"], m_si["U_grid_eV"], "-", color="#15803d", lw=2.3, label=f"MACE-OMAT-0 (k = {mace_json['threefold']['k_eV_per_A2']:.1f} eV/Å²)")
    ax_u.scatter(pbe_si3["r_A"], pbe_si3["U_eV"], color="#111827", s=40, zorder=6, label=f"PBE DFT reference (n=7, k = {pbe_si3['k_eV_A2']:.1f} eV/Å²)")

    ax_f.plot(c_si["r_grid_A"], c_si["F_grid_eV_A"], "-", color="#1e40af", lw=2.3)
    ax_f.plot(m_si["r_grid_A"], m_si["F_grid_eV_A"], "-", color="#15803d", lw=2.3)
    ax_f.plot(pbe_si3["r_grid_A"], pbe_si3["F_grid_eV_A"], ":", color="#111827", lw=2.0)
    ax_f.axhline(0, color="#64748b", lw=0.8, ls="--")

    ax_u.set_title("3-Fold Bulk Si–C Bond (3D $r_0 = 1.764$ Å, $z = 1.29$ Å)", fontsize=10.8, fontweight="bold", pad=8)
    ax_f.set_xlabel("3D Si–C Bond Length $r$ (Å)", fontsize=9.2)
    ax_u.set_ylim(-0.06, 1.92)
    ax_u.set_xlim(1.56, 2.15)
    ax_f.set_xlim(1.56, 2.15)
    ax_u.legend(fontsize=8.0, loc="upper left", framealpha=0.95)

    for ax in axes.ravel():
        ax.grid(True, alpha=0.22)

    plt.tight_layout(h_pad=1.5, w_pad=2.0)
    out = FIG_DIR / "doc_fig2_validated_potentials.png"
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
