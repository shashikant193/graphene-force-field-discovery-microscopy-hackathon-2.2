"""Generate a clean, minimal 2-panel geometry figure for Slide 2 of the 5-slide deck:
Left:  Top-down 2D STEM geometry (ideal graphene vs. averaged measured C positions around 3-fold Si)
Right: Side-view 3D buckling profile from the actual PBE DFT relaxed structure
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from ase.io import read

ROOT = Path("/home/Ubuntu/2026_ML_for_Microscopy/2. Physics Discovery/2.2 Graphen Force-Field Discovery")
OUT = ROOT / "results/figures/slide2_geometry.png"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
})


def build_honeycomb_around_origin(a_cc=1.42, max_r=3.3):
    """Build ideal graphene honeycomb coordinates with a site at (0, 0) and 3 nearest neighbors."""
    a1 = np.array([a_cc * 1.5, a_cc * np.sqrt(3) / 2.0])
    a2 = np.array([a_cc * 1.5, -a_cc * np.sqrt(3) / 2.0])
    basis = [np.array([0.0, 0.0]), np.array([a_cc, 0.0])]
    pts = []
    for i in range(-4, 5):
        for j in range(-4, 5):
            for b in basis:
                p = i * a1 + j * a2 + b
                if np.linalg.norm(p) <= max_r:
                    pts.append(p)
    pts = np.array(pts)
    # Remove duplicates
    uniq = []
    for p in pts:
        if not any(np.linalg.norm(p - q) < 1e-4 for q in uniq):
            uniq.append(p)
    return np.array(uniq)


def main():
    patches = json.loads((ROOT / "ladder/patches.json").read_text())
    shells = patches["stacked_si3"]["shells"]
    # Map ideal shell radius -> measured radial displacement dr
    shell_dr = {
        1.42: shells[0]["radial_disp_dr_A"],  # +0.141 Å
        2.46: shells[1]["radial_disp_dr_A"],  # +0.140 Å
        2.84: shells[2]["radial_disp_dr_A"],  # +0.120 Å
    }

    # Exact PBE DFT relaxed 3-fold Si structure
    atoms = read(ROOT / "dft/si3_relax/relaxed.extxyz")
    si_idx = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s == "Si"][0]
    vecs = []
    for i, s in enumerate(atoms.get_chemical_symbols()):
        if s == "C":
            d = atoms.get_distance(si_idx, i, mic=True, vector=True)
            vecs.append(d)
    vecs = np.array(vecs)
    # Shift z so mean graphene sheet (all C atoms) is at z = 0
    z_mean_c = float(np.mean(vecs[:, 2]))
    z_si = -z_mean_c  # Si height above mean C sheet (~1.29 Å)
    c_pos = vecs.copy()
    c_pos[:, 2] = vecs[:, 2] - z_mean_c  # relative to mean C sheet, with Si at (0, 0, z_si)

    # Rotate xy so one of the 3 nearest C atoms lies along +x axis for a clean side-view slice
    dists = np.linalg.norm(vecs, axis=1)
    nn_idx = np.argsort(dists)[:3]
    nn0 = c_pos[nn_idx[0]]
    phi = np.arctan2(nn0[1], nn0[0])
    ca, sa = np.cos(-phi), np.sin(-phi)
    R = np.array([[ca, -sa], [sa, ca]])
    c_xy_rot = c_pos[:, :2] @ R.T
    c_rot = np.column_stack([c_xy_rot, c_pos[:, 2]])

    # Build figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.35), gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.patch.set_facecolor("white")

    # ============================================================
    # PANEL A: Top-Down 2D STEM Geometry
    # ============================================================
    pts = build_honeycomb_around_origin(a_cc=1.42, max_r=3.15)
    # Draw ideal graphene bonds (dashed light gray)
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = np.linalg.norm(pts[i] - pts[j])
            if 1.35 < d < 1.50:
                ax1.plot([pts[i, 0], pts[j, 0]], [pts[i, 1], pts[j, 1]],
                         color="#CBD5E1", ls="--", lw=1.2, zorder=1)

    # Separate origin (Si) from surrounding carbons
    ideal_c = np.array([p for p in pts if np.linalg.norm(p) > 0.2])
    meas_c = []
    for p in ideal_c:
        r = np.linalg.norm(p)
        # Match nearest shell target
        best_rt = min(shell_dr.keys(), key=lambda rt: abs(r - rt))
        dr = shell_dr[best_rt] if abs(r - best_rt) < 0.25 else 0.0
        meas_c.append(p * ((r + dr) / r))
    meas_c = np.array(meas_c)

    # Draw measured Si-C and C-C bonds (solid navy)
    all_meas = np.vstack([[0.0, 0.0], meas_c])
    for i in range(len(all_meas)):
        for j in range(i + 1, len(all_meas)):
            d = np.linalg.norm(all_meas[i] - all_meas[j])
            if i == 0 and d < 1.75:
                ax1.plot([0, all_meas[j, 0]], [0, all_meas[j, 1]],
                         color="#D97706", lw=2.6, zorder=2)
            elif i > 0 and 1.25 < d < 1.65:
                ax1.plot([all_meas[i, 0], all_meas[j, 0]], [all_meas[i, 1], all_meas[j, 1]],
                         color="#64748B", lw=1.3, alpha=0.8, zorder=2)

    # Plot ideal carbon sites (hollow gray) & measured carbon sites (solid blue)
    ax1.scatter(ideal_c[:, 0], ideal_c[:, 1], s=75, facecolors="white",
                edgecolors="#94A3B8", linewidths=1.4, zorder=3, label="Ideal graphene C")
    ax1.scatter(meas_c[:, 0], meas_c[:, 1], s=85, color="#1D4ED8",
                edgecolors="white", linewidths=0.8, zorder=4, label="Measured STEM C (22 sites)")

    # Plot Si atom at origin
    ax1.scatter([0], [0], s=260, color="#F59E0B", edgecolors="#92400E",
                linewidths=1.6, zorder=6, label="3-fold Si atom")
    ax1.text(0, 0, "Si", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#111827", zorder=7)

    # Exaggerated red arrows on the 3 nearest neighbors showing outward push clearly
    nn3_ideal = [p for p in ideal_c if np.linalg.norm(p) < 1.6]
    for p in nn3_ideal:
        u = p / np.linalg.norm(p)
        start = p + 0.14 * u
        end = p + 0.62 * u
        arr = FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=13,
                              color="#DC2626", lw=1.9, zorder=7)
        ax1.add_patch(arr)

    # Clean single callout placed cleanly above the hexagons (zero overlap)
    ax1.annotate(
        "+0.14 Å push (+7.8σ)\n1.42 Å → 1.58 Å (2D)",
        xy=(1.58, 0.14), xytext=(2.05, 3.15),
        fontsize=9.3, fontweight="bold", color="#B91C1C",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.30", fc="#FEF2F2", ec="#FECACA", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.3, connectionstyle="arc3,rad=-0.22"),
        zorder=8,
    )

    ax1.set_title("A. Top View (Measured: 22 Stacked STEM Sites)", fontsize=11.5, fontweight="bold", color="#111827", pad=10)
    ax1.set_xlim(-3.75, 3.95)
    ax1.set_ylim(-3.85, 3.95)
    ax1.set_aspect("equal")
    ax1.set_xlabel("x (Å)", color="#334155")
    ax1.set_ylabel("y (Å)", color="#334155")
    ax1.legend(loc="lower left", fontsize=8.3, markerscale=0.72, frameon=True, facecolor="white", edgecolor="#E2E8F0")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(alpha=0.18, color="#94A3B8")

    # ============================================================
    # PANEL B: Side View (True 3D Buckling)
    # ============================================================
    # Select a clean continuous ribbon along the x-axis (|y| < 1.65 Å)
    ribbon = c_rot[(np.abs(c_rot[:, 1]) < 1.65) & (np.abs(c_rot[:, 0]) < 4.7)]
    order = np.argsort(ribbon[:, 0])
    rib_sorted = ribbon[order]

    # Reference flat graphene plane line
    ax2.axhline(0.0, color="#CBD5E1", ls="--", lw=1.2, zorder=1)
    ax2.text(-4.6, -0.22, "Flat graphene plane (z = 0)", fontsize=8.5, color="#64748B", ha="left")

    # Connect left and right sides of the graphene sheet smoothly across the ribbon
    left_c = rib_sorted[rib_sorted[:, 0] < -0.2]
    right_c = rib_sorted[rib_sorted[:, 0] > 0.2]

    def smooth_profile(arr):
        xs, zs = [], []
        used = np.zeros(len(arr), dtype=bool)
        for idx_i in range(len(arr)):
            if used[idx_i]:
                continue
            mask = np.abs(arr[:, 0] - arr[idx_i, 0]) < 0.35
            used |= mask
            xs.append(np.mean(arr[mask, 0]))
            zs.append(np.mean(arr[mask, 2]))
        idx = np.argsort(xs)
        return np.array(xs)[idx], np.array(zs)[idx]

    lx, lz = smooth_profile(left_c)
    rx, rz = smooth_profile(right_c)
    ax2.plot(lx, lz, color="#64748B", lw=2.2, zorder=2)
    ax2.plot(rx, rz, color="#64748B", lw=2.2, zorder=2)

    # Nearest C on +x (at ~+1.61 Å) and back-two C projected at ~-0.81 Å
    nn_right = c_rot[nn_idx[0]]
    nn_left_x = float(np.mean(c_rot[nn_idx[1:], 0]))
    nn_left_z = float(np.mean(c_rot[nn_idx[1:], 2]))

    # Draw Si-C 3D bonds
    ax2.plot([0, nn_right[0]], [z_si, nn_right[2]], color="#D97706", lw=3.0, zorder=3)
    ax2.plot([0, nn_left_x], [z_si, nn_left_z], color="#D97706", lw=2.4, alpha=0.8, zorder=3)

    # Plot graphene sheet carbons & Si atom
    ax2.scatter(lx, lz, s=75, color="#1D4ED8", edgecolors="white", linewidths=0.8, zorder=4)
    ax2.scatter(rx, rz, s=75, color="#1D4ED8", edgecolors="white", linewidths=0.8, zorder=4)
    ax2.scatter([nn_left_x, nn_right[0]], [nn_left_z, nn_right[2]], s=95,
                color="#1D4ED8", edgecolors="white", linewidths=1.0, zorder=5)

    ax2.scatter([0], [z_si], s=290, color="#F59E0B", edgecolors="#92400E", linewidths=1.6, zorder=6)
    ax2.text(0, z_si, "Si", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#111827", zorder=7)

    # Clean dashed guide lines for height & 2D projection
    ax2.plot([-1.95, 0], [z_si, z_si], color="#92400E", ls=":", lw=1.3, zorder=2)
    ax2.plot([0, 0], [-0.52, z_si - 0.14], color="#1D4ED8", ls=":", lw=1.3, zorder=2)
    ax2.plot([nn_right[0], nn_right[0]], [-0.52, nn_right[2] - 0.08], color="#1D4ED8", ls=":", lw=1.3, zorder=2)

    # Double-headed arrow for z height cleanly placed to the left (zero overlap!)
    ax2.annotate("", xy=(-1.85, z_si), xytext=(-1.85, 0.0),
                 arrowprops=dict(arrowstyle="<->", color="#92400E", lw=1.5))
    ax2.text(-2.05, z_si * 0.65, "Si pops out\nz = 1.29 Å", ha="right", va="center",
             fontsize=9.5, fontweight="bold", color="#92400E")

    # Label true 3D bond along the slanted orange segment
    ax2.annotate(
        "True 3D bond\n1.76 Å (DFT)",
        xy=(0.82, 0.5 * (z_si + nn_right[2]) + 0.05),
        xytext=(2.35, 1.55),
        fontsize=9.5, fontweight="bold", color="#B45309",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec="#FDE68A", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.3),
        zorder=8,
    )

    # Double-headed arrow for 2D projected length at the bottom
    ax2.annotate("", xy=(nn_right[0], -0.45), xytext=(0.0, -0.45),
                 arrowprops=dict(arrowstyle="<->", color="#1D4ED8", lw=1.6))
    ax2.text(nn_right[0] * 0.5, -0.62, "2D top view (STEM): 1.58 Å",
             ha="center", va="top", fontsize=9.5, fontweight="bold", color="#1D4ED8")

    # Top beam-view arrow ("Microscope looks from above")
    ax2.annotate("STEM views from above (2D only)", xy=(0.0, 2.02), xytext=(0.0, 2.38),
                 ha="center", va="bottom", fontsize=9, color="#475569", style="italic",
                 arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.3))

    ax2.set_title("B. Side View (Simulated: 3D PBE DFT Relaxation)", fontsize=11.5, fontweight="bold", color="#111827", pad=10)
    ax2.set_xlim(-4.8, 4.8)
    ax2.set_ylim(-1.05, 2.68)
    ax2.set_xlabel("Horizontal distance from Si (Å)", color="#334155")
    ax2.set_ylabel("Height above sheet z (Å)", color="#334155")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(alpha=0.18, color="#94A3B8")

    plt.tight_layout(w_pad=2.2)
    plt.savefig(OUT, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    main()
