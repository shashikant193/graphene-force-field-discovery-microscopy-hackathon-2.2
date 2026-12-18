"""Measurements that follow the atoms, not one global image shift.

A single translation does not register this movie. Tiles about 128 px across
want shifts that differ by a couple of pixels, and that difference is larger
than the localization jitter. Silicon is kept only when the same label is
still there on the next frame after the tile shift. One-frame Si labels are
mostly misclassified carbon, and they pull the Si–C peak down onto the C–C
length.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree

from .phase_a import (
    CC_BOND_A,
    CLASS_COLOR,
    CLASS_ORDER,
    DFT_DISPERSION,
    DFT_FUNCTIONAL,
    DFT_SPIN,
    EDGE_GAP_DEG,
    FIGURES,
    FRAME_SECONDS,
    K_CC_LITERATURE,
    KT_EV,
    RESULTS,
    TEMPERATURE_K,
    _jsonify,
    _max_gap_deg,
    _mode,
    _sem,
    carbon_peak_pixels,
    fit_peak,
    load_dataset,
    pair_distances,
    shell_cutoff,
)

TILES = 4
SHIFT_SEARCH_PX = 7.5
INLIER_TOL_PX = 1.8
SI_REPEAT_PX = 2.2
MIN_TILE_INLIERS = 0.45


def execute() -> dict:
    images, frames = load_dataset()
    cc_px, _, per_frame_cc = carbon_peak_pixels(frames)
    scale = CC_BOND_A / cc_px
    cutoff = shell_cutoff(frames, cc_px)
    aligned = align_tiles(frames)
    measured = measure(frames, aligned, cc_px, scale, cutoff)
    inversion = invert(measured["noise"])
    payload = pack(images, cc_px, per_frame_cc, scale, measured, inversion)
    FIGURES.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    write_figures(images, frames, aligned, measured, inversion, scale)
    save_arrays(aligned, measured, scale)
    text = render(payload)
    (RESULTS / "phase_a.md").write_text(text)
    (RESULTS / "phase_a.json").write_text(json.dumps(_jsonify(payload), indent=2) + "\n")
    print(text)
    return payload


def align_tiles(frames: list[np.ndarray]) -> dict:
    """Map every frame onto frame 0 with a smooth shift field.

    Each step estimates the shift on a 4×4 grid by counting how many atoms
    land on an atom in the next frame, then interpolates that grid. Chaining
    those fields puts every frame in frame-0 coordinates.
    """
    n = len(frames)
    step_px = np.zeros(n)
    spread_px = np.zeros(n)
    residuals = []
    example = None
    cum_interp = None
    aligned_xy = [frames[0][:, :2].copy()]
    match = np.ones(n)
    for t in range(1, n):
        field, tile_shifts, tile_centers, resid = _pair_field(frames[t - 1][:, :2], frames[t][:, :2])
        step_px[t] = float(np.median(np.linalg.norm(tile_shifts, axis=1))) if len(tile_shifts) else 0.0
        spread_px[t] = float(np.std(tile_shifts[:, 0])) if len(tile_shifts) else 0.0
        residuals.append(resid)
        if t == 1:
            example = {"centers": tile_centers, "shifts": tile_shifts}
        prev = frames[t - 1][:, :2]
        cum_prev = prev - aligned_xy[-1]
        cum_here = cum_prev + field
        med = np.median(cum_here, axis=0)
        interp = _interpolant(prev, cum_here, med)
        raw = frames[t][:, :2]
        aligned_xy.append(raw - interp(raw))
        d, _ = cKDTree(aligned_xy[-1]).query(aligned_xy[-2], distance_upper_bound=SI_REPEAT_PX)
        match[t] = float(np.isfinite(d).mean())
    return {
        "xy": aligned_xy,
        "step_px": step_px,
        "spread_px": spread_px,
        "residuals_px": np.concatenate(residuals) if residuals else np.zeros((0, 2)),
        "example": example,
        "match_rate": match,
    }


def _pair_field(prev: np.ndarray, curr: np.ndarray):
    tree = cKDTree(curr)
    edges = np.linspace(0.0, 512.0, TILES + 1)
    centers, shifts, residuals = [], [], []
    for i in range(TILES):
        for j in range(TILES):
            sel = (
                (prev[:, 0] >= edges[i]) & (prev[:, 0] < edges[i + 1])
                & (prev[:, 1] >= edges[j]) & (prev[:, 1] < edges[j + 1])
            )
            src = prev[sel]
            found = _best_shift(src, tree)
            if found is None or found[1] < MIN_TILE_INLIERS:
                continue
            shift = found[0]
            centers.append([(edges[i] + edges[i + 1]) / 2, (edges[j] + edges[j + 1]) / 2])
            shifts.append(shift)
            dist, idx = tree.query(src + shift, distance_upper_bound=INLIER_TOL_PX)
            ok = np.isfinite(dist)
            if np.any(ok):
                residuals.append(curr[idx[ok]] - (src[ok] + shift))
    if not shifts:
        zero = np.zeros_like(prev)
        return zero, np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2))
    centers = np.asarray(centers, dtype=float)
    shifts = np.asarray(shifts, dtype=float)
    med = np.median(shifts, axis=0)
    field = _interpolant(centers, shifts, med)(prev)
    resid = np.concatenate(residuals) if residuals else np.zeros((0, 2))
    return field, shifts, centers, resid


def _best_shift(src: np.ndarray, tree: cKDTree):
    if len(src) < 15:
        return None
    best_n, best = -1, np.zeros(2)
    for dy in np.arange(-SHIFT_SEARCH_PX, SHIFT_SEARCH_PX + 1e-9, 1.0):
        base = src + np.array([dy, 0.0])
        for dx in np.arange(-SHIFT_SEARCH_PX, SHIFT_SEARCH_PX + 1e-9, 1.0):
            dist, _ = tree.query(base + np.array([0.0, dx]), distance_upper_bound=INLIER_TOL_PX)
            n_in = int(np.isfinite(dist).sum())
            if n_in > best_n:
                best_n, best = n_in, np.array([dy, dx])
    for dy in np.arange(best[0] - 1.0, best[0] + 1.01, 0.25):
        for dx in np.arange(best[1] - 1.0, best[1] + 1.01, 0.25):
            dist, _ = tree.query(src + np.array([dy, dx]), distance_upper_bound=INLIER_TOL_PX)
            n_in = int(np.isfinite(dist).sum())
            if n_in > best_n:
                best_n, best = n_in, np.array([dy, dx])
    return best, best_n / len(src)


def _interpolant(points: np.ndarray, values: np.ndarray, fill: np.ndarray):
    if len(points) < 3 or np.linalg.matrix_rank(points - points.mean(0)) < 2:
        return lambda xy, fill=fill: np.repeat(np.asarray(fill, dtype=float)[None, :], len(xy), axis=0)
    row = LinearNDInterpolator(points, values[:, 0], fill_value=float(fill[0]))
    col = LinearNDInterpolator(points, values[:, 1], fill_value=float(fill[1]))

    def evaluate(xy):
        return np.column_stack([row(xy), col(xy)])

    return evaluate


def measure(frames, aligned, cc_px, scale, cutoff) -> dict:
    hist_sigma_px, cc_samples = _cc_width(frames, cc_px)
    hist_sigma_A = float(hist_sigma_px * scale)
    resid = aligned["residuals_px"]
    # A frame-to-frame residual is two localizations plus whatever shift the
    # tile grid did not absorb, so this is an upper bound on the bond error.
    sigma_row = float(np.std(resid[:, 0]) / np.sqrt(2.0)) * scale
    sigma_col = float(np.std(resid[:, 1]) / np.sqrt(2.0)) * scale
    sigma_bond = float(np.sqrt((sigma_row / scale) ** 2 + (sigma_col / scale) ** 2) * scale)
    silicon = _confirmed_silicon(frames, cc_px, scale, cutoff)
    raw_si = [int(np.sum(frame[:, 2] > 0.5)) for frame in frames]
    return {
        "drift": {
            "median_step_A": float(np.median(aligned["step_px"][1:]) * scale),
            "max_step_A": float(np.max(aligned["step_px"][1:]) * scale),
            "tile_spread_A": float(np.median(aligned["spread_px"][1:]) * scale),
            "median_match_rate": float(np.median(aligned["match_rate"][1:])),
            "min_match_rate": float(np.min(aligned["match_rate"][1:])),
            "step_A": aligned["step_px"] * scale,
        },
        "counts": {
            "atoms": [int(len(frame)) for frame in frames],
            "raw_si": raw_si,
            "confirmed_si": silicon["per_frame"],
        },
        "bonds": {"sic": silicon["lengths"], "shell_cutoff_A": cutoff * scale},
        "silicon": silicon["classes"],
        "noise": {
            "hist_sigma_A": hist_sigma_A,
            "sigma_row_A": sigma_row,
            "sigma_col_A": sigma_col,
            "sigma_bond_A": sigma_bond,
            "n_inliers": int(len(resid)),
            "upper_bound": True,
        },
        "samples": {
            "cc_A": cc_samples * scale,
            "sic_A": silicon["samples_A"],
            "class_names": silicon["class_names"],
        },
    }


def _cc_width(frames, cc_px):
    sigmas, kept = [], []
    half = 1.8
    for frame in frames:
        distances = pair_distances(frame[:, :2], cc_px * 1.35, frame[:, 2] < 0.5)
        _, sigma, _ = fit_peak(distances, cc_px, half=half)
        sigmas.append(sigma)
        kept.append(distances[(distances >= cc_px - half) & (distances <= cc_px + half)])
    return float(np.median(sigmas)), np.concatenate(kept)


def _confirmed_silicon(frames, cc_px, scale, cutoff) -> dict:
    """Si labels that still have a Si neighbor after the shift to the next frame."""
    per_frame = []
    samples = []
    class_names = []
    by_class_frames = {name: [] for name in CLASS_ORDER}
    frame_medians = []
    upper = min(cutoff, cc_px * 1.35)
    lower = cc_px * 0.85
    for t in range(len(frames) - 1):
        prev, curr = frames[t][:, :2], frames[t + 1][:, :2]
        field, shifts, _, _ = _pair_field(prev, curr)
        si = frames[t][:, 2] > 0.5
        si_next = frames[t + 1][:, 2] > 0.5
        if si.sum() == 0 or si_next.sum() == 0 or len(shifts) == 0:
            per_frame.append(0)
            continue
        predicted = prev[si] + field[si]
        dist, _ = cKDTree(curr[si_next]).query(predicted, distance_upper_bound=SI_REPEAT_PX)
        keep = np.isfinite(dist)
        per_frame.append(int(keep.sum()))
        carbon = ~si
        if carbon.sum() < 4 or not np.any(keep):
            continue
        tree = cKDTree(prev[carbon])
        confirmed = prev[si][keep]
        frame_bonds = []
        frame_class = {name: [] for name in CLASS_ORDER}
        for point in confirmed:
            neigh = tree.query_ball_point(point, cutoff)
            if not neigh:
                continue
            vecs = prev[carbon][neigh] - point
            dists = np.linalg.norm(vecs, axis=1)
            kind = _class_name(len(dists), _max_gap_deg(vecs) if len(vecs) else 360.0)
            class_names.append(kind)
            first = dists[(dists >= lower) & (dists <= upper)]
            if len(first) == 0:
                continue
            samples.append(first)
            bond = float(np.median(first))
            frame_bonds.append(bond)
            frame_class[kind].append(bond)
        if frame_bonds:
            frame_medians.append(float(np.median(frame_bonds)))
        for name, values in frame_class.items():
            if values:
                by_class_frames[name].append(float(np.median(values)))
    # The last frame has no "next" frame; leave its confirmed count at the previous rule.
    per_frame.append(per_frame[-1] if per_frame else 0)
    samples_px = np.concatenate(samples) if samples else np.zeros(0)
    peak_px, peak_sigma_px, _ = (
        fit_peak(samples_px, _mode(samples_px, cc_px * 0.95, cc_px * 1.40), half=1.6)
        if len(samples_px) >= 20 else (float("nan"), float("nan"), float("nan"))
    )
    frame_medians = np.asarray(frame_medians, dtype=float)
    lengths = {
        "n": int(sum(per_frame[:-1])),
        "n_frames": int(len(frame_medians)),
        "median_A": float(np.median(frame_medians) * scale) if len(frame_medians) else None,
        "sem_A": _sem(frame_medians) * scale if len(frame_medians) >= 2 else None,
        "ratio": float(np.median(frame_medians) / cc_px) if len(frame_medians) else None,
        "ratio_sem": (_sem(frame_medians) / cc_px) if len(frame_medians) >= 2 else None,
        "histogram_peak_A": float(peak_px * scale) if np.isfinite(peak_px) else None,
        "histogram_sigma_A": float(peak_sigma_px * scale) if np.isfinite(peak_sigma_px) else None,
        "by_class": {},
    }
    class_counts = {name: int(np.sum(np.asarray(class_names) == name)) if class_names else 0 for name in CLASS_ORDER}
    for name in CLASS_ORDER:
        values = np.asarray(by_class_frames[name], dtype=float)
        lengths["by_class"][name] = {
            "n_observations": class_counts[name],
            "n_frames": int(len(values)),
            "median_A": float(np.median(values) * scale) if len(values) else None,
            "sem_A": _sem(values) * scale if len(values) >= 2 else None,
            "ratio": float(np.median(values) / cc_px) if len(values) else None,
            "ratio_sem": (_sem(values) / cc_px) if len(values) >= 2 else None,
        }
    return {
        "per_frame": per_frame,
        "lengths": lengths,
        "classes": {f"n_{name}": class_counts[name] for name in CLASS_ORDER},
        "samples_A": samples_px * scale,
        "class_names": np.asarray(class_names),
    }


def _class_name(n_neighbors: int, gap_deg: float) -> str:
    if n_neighbors == 4:
        return "fourfold"
    if n_neighbors == 3 and gap_deg < EDGE_GAP_DEG:
        return "threefold"
    if n_neighbors <= 2 or (n_neighbors == 3 and gap_deg >= EDGE_GAP_DEG):
        return "edge"
    return "other"


def invert(noise: dict) -> dict:
    sigma = noise["hist_sigma_A"]
    k_inv = float(KT_EV / sigma**2)
    k_lo, k_hi = K_CC_LITERATURE
    return {
        "sigma_A": sigma,
        "k_inverted_eV_per_A2": k_inv,
        "k_literature_eV_per_A2": [k_lo, k_hi],
        "factor_low": k_lo / k_inv,
        "factor_high": k_hi / k_inv,
        "thermal_sigma_low_A": float(np.sqrt(KT_EV / k_lo)),
        "thermal_sigma_high_A": float(np.sqrt(KT_EV / k_hi)),
        "localization_upper_A": noise["sigma_bond_A"],
    }


def pack(images, cc_px, per_frame_cc, scale, measured, inversion) -> dict:
    atoms = measured["counts"]["atoms"]
    raw = measured["counts"]["raw_si"]
    confirmed = measured["counts"]["confirmed_si"]
    return {
        "calibration": {
            "cc_bond_A": CC_BOND_A,
            "cc_peak_px": cc_px,
            "cc_peak_frame_std_px": float(np.std(per_frame_cc)),
            "scale_A_per_px": scale,
            "field_of_view_nm": scale * images.shape[1] / 10.0,
        },
        "drift": {k: v for k, v in measured["drift"].items() if k != "step_A"},
        "counts": {
            "atoms_first": atoms[0],
            "atoms_last": atoms[-1],
            "raw_si_min": int(min(raw)),
            "raw_si_max": int(max(raw)),
            "confirmed_median": float(np.median(confirmed[:-1])),
            "confirmed_total": measured["bonds"]["sic"]["n"],
        },
        "bonds": measured["bonds"],
        "silicon": measured["silicon"],
        "noise": measured["noise"],
        "inversion": inversion,
        "dft_next": {
            "functional": DFT_FUNCTIONAL,
            "spin_polarized": DFT_SPIN,
            "dispersion": DFT_DISPERSION,
        },
    }


def render(payload: dict) -> str:
    cal = payload["calibration"]
    drift = payload["drift"]
    counts = payload["counts"]
    bonds = payload["bonds"]["sic"]
    noise = payload["noise"]
    inv = payload["inversion"]
    ratio = _fmt_ratio(bonds)
    classes = _fmt_classes(bonds, payload["bonds"]["shell_cutoff_A"])
    return f"""# Phase A — STEM measurements

The pixel scale comes from the C–C peak, set to {CC_BOND_A:.2f} Å. That peak sits at {cal['cc_peak_px']:.2f} px, so one pixel is {cal['scale_A_per_px']:.4f} Å and the field is {cal['field_of_view_nm']:.2f} nm across. The notebook's 16 nm field of view is not the ruler.

The sheet does not move as one rigid shift. On a 4×4 grid the frame-to-frame shift has a median size of {drift['median_step_A']:.2f} Å, and the row component already scatters by {drift['tile_spread_A']:.2f} Å from tile to tile. After that local shift, {100 * drift['median_match_rate']:.0f}% of atoms have a partner within {SI_REPEAT_PX:.1f} px in the next frame (worst frame {100 * drift['min_match_rate']:.0f}%). The other half are misses or atoms at a hole. Long tracks across all 50 frames are not available, and the silicon cut below does not pretend they are.

Detected atoms fall from {counts['atoms_first']} to {counts['atoms_last']}. Raw Si labels run from {counts['raw_si_min']} to {counts['raw_si_max']} per frame. Only about {counts['confirmed_median']:.0f} of those labels in a given frame still have a Si label within {SI_REPEAT_PX * cal['scale_A_per_px']:.2f} Å on the next frame, {counts['confirmed_total']} confirmations in all.

{ratio}

{classes}

The C–C histogram is {noise['hist_sigma_A']:.3f} Å wide. Inverting it at {TEMPERATURE_K:.0f} K, as if that width were thermal, gives {inv['k_inverted_eV_per_A2']:.2f} eV/Å². Phonon and elastic measurements put the C–C stretch at {K_CC_LITERATURE[0]:.0f}–{K_CC_LITERATURE[1]:.0f} eV/Å², a factor of {inv['factor_low']:.0f}–{inv['factor_high']:.0f} stiffer. That stiffness would vibrate by {inv['thermal_sigma_high_A']:.3f}–{inv['thermal_sigma_low_A']:.3f} Å, and a {FRAME_SECONDS:.1f} s frame averages those vibrations away. Atoms that do match the next frame still scatter by {noise['sigma_bond_A']:.3f} Å on a bond after the local shift is removed. That number is an upper bound on localization error, because some of the tile's shift is still left in it, and it is already larger than the histogram width. The width is accounted for without any thermal motion. The peak position is what the movie measures.

Phase B uses {DFT_FUNCTIONAL}, spin-polarized, with no dispersion. A PBE-D3 rerun is reserved for the buckling height of threefold Si.
"""


def _finite(value) -> bool:
    return value is not None and bool(np.isfinite(value))


def _fmt_ratio(bonds: dict) -> str:
    if bonds["ratio"] is None:
        return "No repeated Si–C bonds were measured."
    err = f" ± {bonds['ratio_sem']:.3f}" if _finite(bonds["ratio_sem"]) else ""
    length = f"{bonds['median_A']:.3f} Å"
    if _finite(bonds["sem_A"]):
        length = f"{bonds['median_A']:.3f} ± {bonds['sem_A']:.3f} Å"
    peak = ""
    if bonds["histogram_peak_A"] is not None:
        peak = (
            f" The histogram of the individual bonds peaks at {bonds['histogram_peak_A']:.3f} Å"
            f" and is {bonds['histogram_sigma_A']:.2f} Å wide."
        )
    return (
        f"Across frames, the center of the repeated Si–C distances is {length}, "
        f"{bonds['ratio']:.3f}{err} times the C–C bond. "
        f"That uncertainty is how little the center moves from frame to frame, not the scatter of the bonds.{peak}"
    )


def _fmt_classes(bonds: dict, cutoff_A: float) -> str:
    parts = []
    skipped = []
    for name in CLASS_ORDER:
        stats = bonds["by_class"][name]
        if stats["n_observations"] == 0:
            continue
        if stats["n_frames"] < 5 or stats["median_A"] is None:
            skipped.append(f"{name} ({stats['n_observations']})")
            continue
        err = f" ± {stats['sem_A']:.3f}" if _finite(stats["sem_A"]) else ""
        parts.append(
            f"{stats['n_observations']} {name} observations at {stats['median_A']:.3f}{err} Å "
            f"({stats['ratio']:.3f} times C–C)"
        )
    body = "; ".join(parts) if parts else "none"
    rare = ""
    if skipped:
        rare = " Not used as a length: " + ", ".join(skipped) + "."
    return (
        f"Neighbors are counted inside {cutoff_A:.2f} Å, the gap between the first and second C–C shells. "
        f"Threefold means three carbons and no gap wider than {EDGE_GAP_DEG:.0f}°. "
        f"Edge means fewer carbons than that: a hole edge, or a neighbor the cutoff dropped. "
        f"{body}.{rare}"
    )


def write_figures(images, frames, aligned, measured, inversion, scale) -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
    })
    _fig_drift(aligned, measured, scale)
    _fig_counts(measured)
    _fig_bonds(measured)
    _fig_inversion(measured, inversion)
    _fig_silicon(measured)
    _fig_overlay(images, frames, scale)


def _fig_drift(aligned, measured, scale) -> None:
    step = measured["drift"]["step_A"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7))
    axes[0].plot(np.arange(1, len(step)), step[1:], color="#1f4e79")
    axes[0].axhline(np.median(step[1:]), color="#C4573B", lw=1,
                    label=f"median {np.median(step[1:]):.2f} Å")
    axes[0].set_xlabel("frame step")
    axes[0].set_ylabel("tile-median shift (Å)")
    axes[0].set_title("Drift")
    axes[0].legend(frameon=False)
    example = aligned["example"]
    if example is not None and len(example["shifts"]):
        centers, shifts = example["centers"], example["shifts"]
        axes[1].quiver(
            centers[:, 1], centers[:, 0], shifts[:, 1], -shifts[:, 0],
            angles="xy", scale_units="xy", scale=0.08, color="#1f4e79",
        )
        axes[1].set_xlim(0, 512)
        axes[1].set_ylim(512, 0)
        axes[1].set_aspect("equal")
        axes[1].set_title("Shift field, frame 1 to 2")
        axes[1].set_xlabel("column (px)")
        axes[1].set_ylabel("row (px)")
    fig.tight_layout()
    fig.savefig(FIGURES / "drift.png", dpi=150)
    plt.close(fig)


def _fig_counts(measured) -> None:
    counts = measured["counts"]
    x = np.arange(1, len(counts["atoms"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    axes[0].plot(x, counts["atoms"], color="#1f4e79")
    axes[0].set_xlabel("frame")
    axes[0].set_ylabel("detected atoms")
    axes[0].set_title("Atoms remaining")
    axes[1].plot(x, counts["raw_si"], color="#C4573B", label="raw label")
    axes[1].plot(x[:-1], counts["confirmed_si"][:-1], color="#1f4e79", label="repeats next frame")
    axes[1].set_xlabel("frame")
    axes[1].set_ylabel("silicon count")
    axes[1].set_title("Silicon")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "counts.png", dpi=150)
    plt.close(fig)


def _fig_bonds(measured) -> None:
    sic = measured["bonds"]["sic"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    axes[0].hist(measured["samples"]["cc_A"], bins=48, color="#1f4e79")
    axes[0].axvline(CC_BOND_A, color="black", lw=1)
    axes[0].set_xlabel("C–C distance (Å)")
    axes[0].set_ylabel("bond samples")
    axes[0].set_title(f"C–C width {measured['noise']['hist_sigma_A']:.3f} Å")
    samples = measured["samples"]["sic_A"]
    if len(samples):
        axes[1].hist(samples, bins=40, color="#C4573B")
        if sic["histogram_peak_A"] is not None:
            axes[1].axvline(sic["histogram_peak_A"], color="black", lw=1)
        axes[1].set_xlabel("Si–C distance (Å)")
        title = "Si–C"
        if sic["histogram_peak_A"] is not None:
            title = f"Si–C peak {sic['histogram_peak_A']:.2f} Å, width {sic['histogram_sigma_A']:.2f} Å"
        axes[1].set_title(title)
    fig.tight_layout()
    fig.savefig(FIGURES / "bond_lengths.png", dpi=150)
    plt.close(fig)


def _fig_inversion(measured, inversion) -> None:
    samples = measured["samples"]["cc_A"]
    k_inv = inversion["k_inverted_eV_per_A2"]
    k_lo, k_hi = inversion["k_literature_eV_per_A2"]
    bins = np.linspace(samples.min(), samples.max(), 46)
    hist, edges = np.histogram(samples, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = np.diff(edges)
    keep = hist >= max(20, int(0.02 * hist.max()))
    density = hist / max(hist.sum(), 1) / width
    energy = np.full_like(centers, np.nan, dtype=float)
    energy[keep] = -KT_EV * np.log(np.maximum(density[keep], 1e-12))
    energy -= np.nanmin(energy)
    grid = np.linspace(CC_BOND_A - 0.35, CC_BOND_A + 0.35, 400)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
    axes[0].plot(centers[keep], energy[keep], color="#1f4e79", lw=2, label="inverted histogram")
    axes[0].plot(grid, 0.5 * k_lo * (grid - CC_BOND_A) ** 2, color="#C4573B", lw=1.2, label="25 eV/Å²")
    axes[0].plot(grid, 0.5 * k_hi * (grid - CC_BOND_A) ** 2, color="#C4573B", lw=1.2, ls="--", label="45 eV/Å²")
    finite = energy[keep]
    axes[0].set_ylim(-0.005, max(0.06, float(np.nanpercentile(finite, 92)) * 1.15))
    axes[0].set_xlim(grid[0], grid[-1])
    axes[0].set_xlabel("C–C distance (Å)")
    axes[0].set_ylabel("U (eV)")
    axes[0].set_title("Boltzmann inversion")
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].barh([1], [k_inv], color="#1f4e79", height=0.45)
    axes[1].plot([k_lo, k_hi], [0, 0], color="#C4573B", lw=8, solid_capstyle="butt")
    axes[1].set_yticks([0, 1])
    axes[1].set_yticklabels(["published range", "this histogram"])
    axes[1].set_ylim(-0.7, 1.7)
    axes[1].set_xlabel("C–C stiffness (eV/Å²)")
    axes[1].set_title(f"{inversion['factor_low']:.0f}–{inversion['factor_high']:.0f}× too soft")
    fig.tight_layout()
    fig.savefig(FIGURES / "inversion.png", dpi=150)
    plt.close(fig)


def _fig_silicon(measured) -> None:
    names = list(CLASS_ORDER)
    counts = [measured["silicon"][f"n_{name}"] for name in names]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.bar(names, counts, color=[CLASS_COLOR[name] for name in names])
    ax.set_ylabel("repeated Si observations")
    ax.set_title("Coordination of Si that repeat")
    fig.tight_layout()
    fig.savefig(FIGURES / "silicon.png", dpi=150)
    plt.close(fig)


def _fig_overlay(images, frames, scale) -> None:
    # Confirmed Si on frame 1: those that repeat on frame 2.
    prev, curr = frames[0][:, :2], frames[1][:, :2]
    field, shifts, _, _ = _pair_field(prev, curr)
    si = frames[0][:, 2] > 0.5
    si_next = frames[1][:, 2] > 0.5
    predicted = prev[si] + field[si]
    dist, _ = cKDTree(curr[si_next]).query(predicted, distance_upper_bound=SI_REPEAT_PX)
    keep = np.isfinite(dist)
    confirmed = np.zeros(len(frames[0]), dtype=bool)
    confirmed[np.flatnonzero(si)[keep]] = True
    rejected = si & ~confirmed
    fig, ax = plt.subplots(figsize=(6.3, 6.3))
    ax.imshow(images[0, :, :, 0], cmap="gray")
    other = ~si
    ax.scatter(frames[0][other, 1], frames[0][other, 0], s=6, c="#8ec1ef", linewidths=0)
    ax.scatter(frames[0][rejected, 1], frames[0][rejected, 0], s=28, c="#e0b44a", marker="x",
               linewidths=1.0, label=f"Si label, not repeated ({int(rejected.sum())})")
    ax.scatter(frames[0][confirmed, 1], frames[0][confirmed, 0], s=64, c="#C4573B", marker="*",
               label=f"repeats in frame 2 ({int(confirmed.sum())})")
    ax.set_xlim(0, images.shape[2])
    ax.set_ylim(images.shape[1], 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Frame 1")
    ax.legend(loc="upper right", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(FIGURES / "silicon_overlay.png", dpi=150)
    plt.close(fig)
    del scale


def save_arrays(aligned, measured, scale) -> None:
    np.savez_compressed(
        RESULTS / "phase_a_tracks.npz",
        step_A=measured["drift"]["step_A"],
        scale_A_per_px=np.array([scale]),
        cc_A=measured["samples"]["cc_A"],
        sic_A=measured["samples"]["sic_A"],
        sic_class=measured["samples"]["class_names"],
        residuals_px=aligned["residuals_px"],
    )


# Imported names used by the summary live in phase_a. Path is re-exported for clarity.
_ = Path
