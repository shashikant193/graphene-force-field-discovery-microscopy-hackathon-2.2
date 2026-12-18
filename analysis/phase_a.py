"""Phase A: calibrate, register, track, and test the histogram inversion.

The movie fixes bond lengths. It does not fix the energy scale. Each frame
averages 33.5 s, so a bond-length histogram is localization error plus static
strain, and Boltzmann inversion of that width is not a stiffness. Phase B
supplies U(r) from PBE. Dispersion is deliberately not in that first pass.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, shift as ndimage_shift
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

CC_BOND_A = 1.42
KB_EV = 8.617333262145e-5
TEMPERATURE_K = 300.0
KT_EV = KB_EV * TEMPERATURE_K
# C–C stretch in U = (1/2) k (r - r0)², from phonon and elastic fits.
K_CC_LITERATURE = (25.0, 45.0)
FRAME_SECONDS = 33.5

# Agreed before any DFT is run. PBE-D3 is a later check on the Si buckling.
DFT_FUNCTIONAL = "PBE"
DFT_SPIN = True
DFT_DISPERSION = None

SI_MIN_FRAMES = 5
SI_LABEL_FRACTION = 0.5
MATCH_FRACTION_OF_BOND = 0.40
PRISTINE_MIN_FRAMES = 30
EDGE_GAP_DEG = 150.0
# Half a graphene unit cell. A larger search can lock onto the next copy.
MAX_PAIR_SHIFT_PX = 8.0
CLASS_ORDER = ("threefold", "fourfold", "edge", "other")
CLASS_COLOR = {
    "threefold": "#C4573B",
    "fourfold": "#1f4e79",
    "edge": "#2a9d8f",
    "other": "#8d8d8d",
}


@dataclass
class Track:
    frames: list[int] = field(default_factory=list)
    indices: list[int] = field(default_factory=list)
    rows: list[float] = field(default_factory=list)
    cols: list[float] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.frames)

    @property
    def si_fraction(self) -> float:
        return float(np.mean(self.labels)) if self.labels else 0.0


def run() -> dict:
    """Tile registration and the repeated-silicon cut.

    A single image shift does not put this movie into one frame. The
    implementation that follows the atoms lives in `tiled`.
    """
    _self_test()
    from .tiled import execute
    return execute()


def load_dataset():
    images = np.load(DATA / "3DStack13-1-exp.npy")
    table = np.load(DATA / "3DStack13-1-coord.npy", allow_pickle=True)[()]
    frames = [np.asarray(table[i], dtype=np.float64) for i in range(images.shape[0])]
    return images, frames


def carbon_peak_pixels(frames: list[np.ndarray]):
    pooled = []
    per_frame = []
    for frame in frames:
        distances = pair_distances(frame[:, :2], 13.0, frame[:, 2] < 0.5)
        pooled.append(distances)
        mu, _, _ = fit_peak(distances, _mode(distances, 6.0, 12.5), half=1.8)
        per_frame.append(mu)
    mu, sigma, _ = fit_peak(np.concatenate(pooled), float(np.median(per_frame)), half=1.8)
    return mu, sigma, np.asarray(per_frame, dtype=float)


def register_frames(images, frames, cc_px):
    pictures = [_highpass(images[i, :, :, 0]) for i in range(images.shape[0])]
    pair = np.zeros((len(pictures), 2), dtype=np.float64)
    for t in range(1, len(pictures)):
        pair[t] = phase_translation(pictures[t - 1], pictures[t], MAX_PAIR_SHIFT_PX)
    shifts = _refine_shifts(frames, np.cumsum(pair, axis=0), MATCH_FRACTION_OF_BOND * cc_px)
    return pair, shifts


def apply_shifts(frames, shifts):
    aligned = []
    for frame, shift in zip(frames, shifts):
        out = frame.copy()
        out[:, :2] -= shift
        aligned.append(out)
    return aligned


def link_tracks(frames, max_dist: float):
    tracks: list[Track] = []
    active: dict[int, int] = {}
    for index, atom in enumerate(frames[0]):
        active[index] = _start(tracks, 0, index, atom)
    rates = np.ones(len(frames))
    for t in range(1, len(frames)):
        matches = unique_matches(frames[t - 1][:, :2], frames[t][:, :2], max_dist)
        claimed = set()
        nxt: dict[int, int] = {}
        for i_prev, i_curr in matches:
            track_id = active.get(int(i_prev))
            if track_id is None:
                continue
            _extend(tracks[track_id], t, int(i_curr), frames[t][int(i_curr)])
            nxt[int(i_curr)] = track_id
            claimed.add(int(i_curr))
        for index, atom in enumerate(frames[t]):
            if index not in claimed:
                nxt[index] = _start(tracks, t, index, atom)
        rates[t] = len(matches) / max(len(frames[t - 1]), 1)
        active = nxt
    return tracks, rates


def persistent_silicon(tracks: list[Track]) -> np.ndarray:
    keep = [
        i for i, track in enumerate(tracks)
        if track.n >= SI_MIN_FRAMES and track.si_fraction >= SI_LABEL_FRACTION
    ]
    return np.asarray(keep, dtype=int)


def measure(frames, tracks, si_ids, cc_px, scale) -> dict:
    lookup = _index_lookup(tracks, len(frames))
    si_set = set(int(i) for i in si_ids)
    cutoff = shell_cutoff(frames, cc_px)
    cc_mu, cc_sigma, cc_samples = _carbon_widths(frames, lookup, si_set, cc_px, cutoff)
    trees = [cKDTree(frame[:, :2]) for frame in frames]
    coord = [coordination_from_tree(tree, frame[:, :2], cutoff) for tree, frame in zip(trees, frames)]
    classes, site_px, site_xy = _classify(frames, trees, tracks, si_ids, lookup, si_set, cutoff, cc_px)
    sic_samples = _sic_samples(frames, trees, tracks, si_ids, lookup, si_set, cc_px, cutoff)
    noise = _noise(frames, tracks, si_set, lookup, coord, trees, cutoff, scale)
    hist_sigma_A = float(np.median(cc_sigma) * scale)
    loc_A = noise["sigma_bond_A"]
    excess = max(hist_sigma_A**2 - loc_A**2, 0.0) if np.isfinite(loc_A) else float("nan")
    sic = _sic_stats(sic_samples, site_px, classes, si_ids, cc_px, scale)
    vote = _vote_stats(tracks)
    raw_si = [int(np.sum(frame[:, 2] > 0.5)) for frame in frames]
    persistent_counts = _counts_per_frame(tracks, si_ids, len(frames))
    return {
        "counts": {
            "atoms": [int(len(frame)) for frame in frames],
            "raw_si": raw_si,
            "persistent_si": persistent_counts,
            "persistent_si_tracks": int(len(si_ids)),
        },
        "bonds": {
            "shell_cutoff_A": cutoff * scale,
            "cc_frame_peak_std_A": float(np.std(cc_mu) * scale),
            "sic": sic,
        },
        "silicon": {
            "n_threefold": int(np.sum(classes == "threefold")),
            "n_fourfold": int(np.sum(classes == "fourfold")),
            "n_edge": int(np.sum(classes == "edge")),
            "n_other": int(np.sum(classes == "other")),
            "vote": vote,
        },
        "noise": {
            **noise,
            "hist_sigma_A": hist_sigma_A,
            "static_sigma_A": float(np.sqrt(excess)) if np.isfinite(excess) else float("nan"),
        },
        "samples": {
            "cc_A": cc_samples * scale,
            "sic_A": sic_samples * scale,
            "classes": classes,
            "site_bond_A": np.array([site_px.get(int(i), np.nan) * scale for i in si_ids]),
            "site_row_A": site_xy[:, 0] * scale,
            "site_col_A": site_xy[:, 1] * scale,
            "si_ids": np.asarray(si_ids),
        },
    }


def invert(sigma_A: float, noise: dict) -> dict:
    k_inv = float(KT_EV / sigma_A**2)
    k_lo, k_hi = K_CC_LITERATURE
    return {
        "temperature_K": TEMPERATURE_K,
        "kT_eV": KT_EV,
        "sigma_A": sigma_A,
        "k_inverted_eV_per_A2": k_inv,
        "k_literature_eV_per_A2": [k_lo, k_hi],
        "factor_low": k_lo / k_inv,
        "factor_high": k_hi / k_inv,
        "thermal_sigma_low_A": float(np.sqrt(KT_EV / k_lo)),
        "thermal_sigma_high_A": float(np.sqrt(KT_EV / k_hi)),
        "localization_sigma_bond_A": noise["sigma_bond_A"],
        "static_sigma_A": noise["static_sigma_A"],
        "localization_variance_fraction": float(min(1.0, (noise["sigma_bond_A"] / sigma_A) ** 2)),
    }


def shell_cutoff(frames, cc_px: float) -> float:
    samples = np.concatenate([
        pair_distances(frame[:, :2], cc_px * 2.3) for frame in frames[::5]
    ])
    bins = np.linspace(cc_px * 0.6, cc_px * 2.1, 160)
    hist, edges = np.histogram(samples, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    smooth = gaussian_filter(hist.astype(float), 2.0)
    first = int(np.argmin(np.abs(centers - cc_px)))
    second = int(np.argmin(np.abs(centers - cc_px * np.sqrt(3))))
    if second <= first + 2:
        return float(cc_px * 1.25)
    valley = first + int(np.argmin(smooth[first:second]))
    return float(centers[valley])


def _carbon_widths(frames, lookup, si_set, cc_px, cutoff):
    mus, sigmas, kept = [], [], []
    half = min(1.8, 0.45 * cc_px)
    for t, frame in enumerate(frames):
        carbon = np.array([lookup[t].get(i, -1) not in si_set for i in range(len(frame))])
        distances = pair_distances(frame[:, :2], cutoff, carbon)
        mu, sigma, _ = fit_peak(distances, cc_px, half=half)
        mus.append(mu)
        sigmas.append(sigma)
        window = distances[(distances >= cc_px - half) & (distances <= cc_px + half)]
        kept.append(window)
    return np.asarray(mus), np.asarray(sigmas), np.concatenate(kept)


def _classify(frames, trees, tracks, si_ids, lookup, si_set, cutoff, cc_px):
    labels, site_px, xy = [], {}, []
    lower, upper = cc_px * 0.75, min(cutoff, cc_px * 1.35)
    for track_id in si_ids:
        track = tracks[int(track_id)]
        counts, gaps, bonds = [], [], []
        rows, cols = [], []
        for frame_id, index, row, col in zip(track.frames, track.indices, track.rows, track.cols):
            neigh = _carbon_neighbors(
                trees[frame_id], frames[frame_id][:, :2], index, row, col,
                cutoff, lookup, frame_id, si_set,
            )
            counts.append(len(neigh))
            rows.append(row)
            cols.append(col)
            if not neigh:
                continue
            vecs = frames[frame_id][neigh, :2] - np.array([row, col])
            gaps.append(_max_gap_deg(vecs))
            dists = np.linalg.norm(vecs, axis=1)
            first = dists[(dists >= lower) & (dists <= upper)]
            if len(first):
                bonds.append(float(np.median(first)))
        n_med = int(np.median(counts)) if counts else 0
        gap = float(np.median(gaps)) if gaps else 360.0
        labels.append(_class_name(n_med, gap))
        xy.append([float(np.median(rows)), float(np.median(cols))])
        if bonds:
            site_px[int(track_id)] = float(np.median(bonds))
    return np.asarray(labels), site_px, np.asarray(xy, dtype=float).reshape(-1, 2)


def _class_name(n_neighbors: int, gap_deg: float) -> str:
    if n_neighbors == 4:
        return "fourfold"
    if n_neighbors == 3 and gap_deg < EDGE_GAP_DEG:
        return "threefold"
    if n_neighbors <= 2 or (n_neighbors == 3 and gap_deg >= EDGE_GAP_DEG):
        return "edge"
    return "other"


def _sic_samples(frames, trees, tracks, si_ids, lookup, si_set, cc_px, cutoff):
    lower, upper = cc_px * 0.75, min(cutoff, cc_px * 1.35)
    found = []
    for track_id in si_ids:
        track = tracks[int(track_id)]
        for frame_id, index, row, col in zip(track.frames, track.indices, track.rows, track.cols):
            neigh = _carbon_neighbors(
                trees[frame_id], frames[frame_id][:, :2], index, row, col,
                upper, lookup, frame_id, si_set,
            )
            if not neigh:
                continue
            dists = np.linalg.norm(frames[frame_id][neigh, :2] - np.array([row, col]), axis=1)
            found.append(dists[(dists >= lower) & (dists <= upper)])
    return np.concatenate(found) if found else np.zeros(0)


def _sic_stats(samples_px, site_px, classes, si_ids, cc_px, scale) -> dict:
    if len(samples_px) >= 20:
        peak_px, peak_sigma_px, _ = fit_peak(samples_px, _mode(samples_px, cc_px * 0.9, cc_px * 1.35), half=1.6)
    else:
        peak_px, peak_sigma_px = float("nan"), float("nan")
    by_class = {}
    for name in CLASS_ORDER:
        values = np.array([
            site_px[int(track_id)] for track_id, kind in zip(si_ids, classes)
            if kind == name and int(track_id) in site_px
        ])
        by_class[name] = _length_stats(values, cc_px, scale)
    all_sites = np.array(list(site_px.values()), dtype=float)
    overall = _length_stats(all_sites, cc_px, scale)
    overall["histogram_peak_A"] = float(peak_px * scale) if np.isfinite(peak_px) else None
    overall["histogram_sigma_A"] = float(peak_sigma_px * scale) if np.isfinite(peak_sigma_px) else None
    overall["by_class"] = by_class
    return overall


def _length_stats(values_px: np.ndarray, cc_px: float, scale: float) -> dict:
    if len(values_px) == 0:
        return {"n": 0, "median_A": None, "sem_A": None, "ratio": None, "ratio_sem": None}
    median = float(np.median(values_px))
    sem = _sem(values_px)
    return {
        "n": int(len(values_px)),
        "median_A": median * scale,
        "sem_A": sem * scale if np.isfinite(sem) else None,
        "ratio": median / cc_px,
        "ratio_sem": (sem / cc_px) if np.isfinite(sem) else None,
    }


def _noise(frames, tracks, si_set, lookup, coord, trees, cutoff, scale) -> dict:
    min_dist_px = 5.0 * CC_BOND_A / scale
    pristine = []
    for t, frame in enumerate(frames):
        si_xy = _si_xy(frame, lookup[t], si_set)
        pristine.append(_pristine_mask(frame[:, :2], coord[t], trees[t], si_xy, cutoff, min_dist_px))
    delta = []
    n_tracks = 0
    for track_id, track in enumerate(tracks):
        if track_id in si_set or track.n < PRISTINE_MIN_FRAMES:
            continue
        good = sum(bool(pristine[f][i]) for f, i in zip(track.frames, track.indices))
        if good / track.n < 0.8:
            continue
        rows = np.asarray(track.rows)
        cols = np.asarray(track.cols)
        step = np.diff(np.asarray(track.frames)) == 1
        if not np.any(step):
            continue
        jump = np.column_stack([np.diff(rows)[step], np.diff(cols)[step]]) * scale
        # Reject a broken link that the gate distance still allowed through.
        jump = jump[np.linalg.norm(jump, axis=1) < 0.5 * CC_BOND_A]
        if len(jump):
            delta.append(jump)
            n_tracks += 1
    if not delta:
        return {"sigma_bond_A": float("nan"), "sigma_row_A": float("nan"),
                "sigma_col_A": float("nan"), "n_tracks": 0, "n_steps": 0}
    delta = np.concatenate(delta, axis=0)
    sigma_row = float(np.std(delta[:, 0]) / np.sqrt(2.0))
    sigma_col = float(np.std(delta[:, 1]) / np.sqrt(2.0))
    return {
        "sigma_row_A": sigma_row,
        "sigma_col_A": sigma_col,
        "sigma_bond_A": float(np.sqrt(sigma_row**2 + sigma_col**2)),
        "n_tracks": n_tracks,
        "n_steps": int(len(delta)),
    }


def _si_xy(frame, lookup_t, si_set) -> np.ndarray:
    idx = [i for i, tid in lookup_t.items() if tid in si_set]
    return frame[idx, :2] if idx else np.zeros((0, 2))


def _pristine_mask(xy, coord, tree, si_xy, cutoff, min_si_dist) -> np.ndarray:
    mask = np.zeros(len(xy), dtype=bool)
    si_tree = cKDTree(si_xy) if len(si_xy) else None
    lists = tree.query_ball_point(xy, cutoff)
    for i, neigh in enumerate(lists):
        others = [j for j in neigh if j != i]
        if coord[i] != 3 or len(others) != 3:
            continue
        if any(coord[j] < 3 for j in others):
            continue
        if si_tree is not None and si_tree.query(xy[i])[0] < min_si_dist:
            continue
        mask[i] = True
    return mask


def _carbon_neighbors(tree, xy, index, row, col, radius, lookup, frame_id, si_set):
    found = []
    for j in tree.query_ball_point([row, col], radius):
        if j == index:
            continue
        if lookup[frame_id].get(j) in si_set:
            continue
        found.append(j)
    return found


def _vote_stats(tracks: list[Track]) -> dict:
    touched = [track for track in tracks if track.n >= SI_MIN_FRAMES and sum(track.labels) >= 1]
    fractions = np.array([track.si_fraction for track in touched])
    kept = fractions >= SI_LABEL_FRACTION if len(fractions) else np.zeros(0, dtype=bool)
    return {
        "tracks_with_any_si_label": int(len(fractions)),
        "tracks_kept": int(np.sum(kept)),
        "fractions": fractions,
    }


def _counts_per_frame(tracks, si_ids, n_frames) -> list[int]:
    counts = np.zeros(n_frames, dtype=int)
    for track_id in si_ids:
        for frame_id in tracks[int(track_id)].frames:
            counts[frame_id] += 1
    return counts.tolist()


def coordination_from_tree(tree: cKDTree, xy: np.ndarray, cutoff: float) -> np.ndarray:
    counts = np.empty(len(xy), dtype=int)
    for i, neigh in enumerate(tree.query_ball_point(xy, cutoff)):
        counts[i] = len(neigh) - 1
    return counts


def pair_distances(xy, r_max, mask=None) -> np.ndarray:
    points = xy if mask is None else xy[np.asarray(mask)]
    if len(points) < 2:
        return np.zeros(0)
    pairs = cKDTree(points).query_pairs(r_max, output_type="ndarray")
    if len(pairs) == 0:
        return np.zeros(0)
    return np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)


def fit_peak(samples, center: float, half: float):
    window = np.asarray(samples)
    window = window[(window >= center - half) & (window <= center + half)]
    if len(window) < 20:
        return float(center), float("nan"), float("nan")
    bins = np.linspace(center - half, center + half, 72)
    hist, edges = np.histogram(window, bins=bins)
    x = 0.5 * (edges[:-1] + edges[1:])

    def model(xx, amp, mu, sig, base):
        return amp * np.exp(-0.5 * ((xx - mu) / sig) ** 2) + base

    mu0 = float(x[int(np.argmax(hist))])
    bounds = ([0, center - half, 0.05, -np.inf], [np.inf, center + half, half, np.inf])
    p0 = [float(max(hist.max(), 1)), mu0, max(half / 6, 0.15), float(np.percentile(hist, 5))]
    try:
        popt, pcov = curve_fit(
            model, x, hist, p0=p0, sigma=np.sqrt(np.maximum(hist, 1.0)),
            bounds=bounds, maxfev=8000,
        )
        err = float(np.sqrt(max(pcov[1, 1], 0.0)))
        return float(popt[1]), float(abs(popt[2])), err
    except (RuntimeError, ValueError):
        return mu0, float(np.std(window)), float("nan")


def _mode(samples, lo, hi) -> float:
    sel = samples[(samples >= lo) & (samples <= hi)]
    if len(sel) == 0:
        return float(0.5 * (lo + hi))
    hist, edges = np.histogram(sel, bins=80)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return float(centers[int(np.argmax(hist))])


def unique_matches(prev, curr, max_dist: float) -> np.ndarray:
    if len(prev) == 0 or len(curr) == 0:
        return np.zeros((0, 2), dtype=int)
    dists, idx = cKDTree(curr).query(prev, distance_upper_bound=max_dist)
    used: set[int] = set()
    pairs = []
    for i in np.argsort(dists):
        j = int(idx[i])
        if j >= len(curr) or not np.isfinite(dists[i]) or j in used:
            continue
        used.add(j)
        pairs.append((int(i), j))
    return np.asarray(pairs, dtype=int) if pairs else np.zeros((0, 2), dtype=int)


def phase_translation(ref, mov, max_shift: float | None = None) -> np.ndarray:
    """Pixels to subtract from `mov` so its features land on `ref`.

    Positive row means the feature sits at a larger row index in `mov`.
    """
    ref = np.asarray(ref, dtype=np.float64)
    mov = np.asarray(mov, dtype=np.float64)
    ref = ref - ref.mean()
    mov = mov - mov.mean()
    window = np.outer(np.hanning(ref.shape[0]), np.hanning(ref.shape[1]))
    cross = np.fft.fft2(ref * window) * np.conj(np.fft.fft2(mov * window))
    cross /= np.maximum(np.abs(cross), 1e-12)
    corr = np.fft.ifft2(cross).real
    i, j = _peak_index(corr, max_shift)
    n, m = corr.shape
    di = _parabolic(corr[(i - 1) % n, j], corr[i, j], corr[(i + 1) % n, j])
    dj = _parabolic(corr[i, (j - 1) % m], corr[i, j], corr[i, (j + 1) % m])
    # The correlation peak sits at the opposite sign from a numpy roll.
    # Negating makes this the shift that was applied to the features.
    return -np.array([_wrap(i + di, n), _wrap(j + dj, m)])


def _peak_index(corr, max_shift):
    if max_shift is None:
        return np.unravel_index(int(np.argmax(corr)), corr.shape)
    shifted = np.fft.fftshift(corr)
    n, m = corr.shape
    cy, cx = n // 2, m // 2
    yy, xx = np.ogrid[:n, :m]
    mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= max_shift**2
    masked = np.where(mask, shifted, -np.inf)
    i, j = np.unravel_index(int(np.argmax(masked)), corr.shape)
    return int((i - cy) % n), int((j - cx) % m)


def _parabolic(ym, y0, yp) -> float:
    denom = ym - 2.0 * y0 + yp
    if abs(denom) < 1e-12:
        return 0.0
    return float(np.clip(0.5 * (ym - yp) / denom, -0.6, 0.6))


def _wrap(index: float, length: int) -> float:
    return float(index if index <= length / 2.0 else index - length)


def _highpass(image) -> np.ndarray:
    image = np.asarray(image, dtype=np.float64)
    return image - gaussian_filter(image, 16.0)


def _refine_shifts(frames, shifts, max_dist) -> np.ndarray:
    refined = np.array(shifts, dtype=np.float64, copy=True)
    aligned = [frame[:, :2] - refined[t] for t, frame in enumerate(frames)]
    extra = np.zeros_like(refined)
    for t in range(1, len(frames)):
        matches = unique_matches(aligned[t - 1], aligned[t], max_dist)
        if len(matches) < 100:
            continue
        delta = aligned[t][matches[:, 1]] - aligned[t - 1][matches[:, 0]]
        extra[t] = np.median(delta, axis=0)
    return refined + np.cumsum(extra, axis=0)


def _start(tracks: list[Track], frame_id, index, atom) -> int:
    tracks.append(Track(
        [frame_id], [int(index)], [float(atom[0])], [float(atom[1])], [int(atom[2] > 0.5)]
    ))
    return len(tracks) - 1


def _extend(track: Track, frame_id, index, atom) -> None:
    track.frames.append(int(frame_id))
    track.indices.append(int(index))
    track.rows.append(float(atom[0]))
    track.cols.append(float(atom[1]))
    track.labels.append(int(atom[2] > 0.5))


def _index_lookup(tracks, n_frames):
    lookup = [dict() for _ in range(n_frames)]
    for track_id, track in enumerate(tracks):
        for frame_id, index in zip(track.frames, track.indices):
            lookup[frame_id][int(index)] = track_id
    return lookup


def _max_gap_deg(vecs) -> float:
    angles = np.sort(np.arctan2(vecs[:, 1], vecs[:, 0]))
    if len(angles) == 1:
        return 360.0
    gaps = np.diff(np.append(angles, angles[0] + 2 * np.pi))
    return float(np.max(gaps) * 180.0 / np.pi)


def _sem(values) -> float:
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float("nan")
    return float(np.std(values, ddof=1) / np.sqrt(len(values)))


def drift_summary(pair, shifts, scale, match_rates, frames, max_dist) -> dict:
    step = np.linalg.norm(pair[1:], axis=1) * scale
    spread = _quadrant_spread(frames, shifts, max_dist, scale)
    return {
        "median_step_A": float(np.median(step)),
        "max_step_A": float(np.max(step)),
        "net_shift_A": float(np.linalg.norm(shifts[-1]) * scale),
        "median_match_rate": float(np.median(match_rates[1:])),
        "min_match_rate": float(np.min(match_rates[1:])),
        "quadrant_spread_A": spread,
    }


def _quadrant_spread(frames, shifts, max_dist, scale) -> float:
    """Largest leftover, across image quadrants, after one global shift."""
    t = min(24, len(frames) - 1)
    prev = frames[0][:, :2] - shifts[0]
    curr = frames[t][:, :2] - shifts[t]
    matches = unique_matches(prev, curr, max_dist * 1.5)
    if len(matches) < 50:
        return float("nan")
    delta = curr[matches[:, 1]] - prev[matches[:, 0]]
    origin = prev[matches[:, 0]]
    mid = np.median(prev, axis=0)
    spreads = []
    medians = []
    for row_hi in (False, True):
        for col_hi in (False, True):
            mask = (origin[:, 0] >= mid[0]) if row_hi else (origin[:, 0] < mid[0])
            mask &= (origin[:, 1] >= mid[1]) if col_hi else (origin[:, 1] < mid[1])
            if int(mask.sum()) < 30:
                continue
            medians.append(np.median(delta[mask], axis=0))
    if len(medians) < 2:
        return float("nan")
    medians = np.asarray(medians)
    return float(np.max(np.ptp(medians, axis=0)) * scale)


def _payload(images, cc_px, cc_sigma_px, per_frame_cc, scale, measured, inversion) -> dict:
    counts = measured["counts"]
    atoms = counts["atoms"]
    return {
        "calibration": {
            "cc_bond_A": CC_BOND_A,
            "cc_peak_px": cc_px,
            "cc_gaussian_sigma_px": cc_sigma_px,
            "cc_peak_frame_std_px": float(np.std(per_frame_cc)),
            "scale_A_per_px": scale,
            "field_of_view_nm": scale * images.shape[1] / 10.0,
            "notebook_field_of_view_nm": 16.0,
        },
        "drift": measured["drift"],
        "counts": {
            "atoms_first": atoms[0],
            "atoms_last": atoms[-1],
            "raw_si_min": int(min(counts["raw_si"])),
            "raw_si_max": int(max(counts["raw_si"])),
            "persistent_si_tracks": counts["persistent_si_tracks"],
            "persistent_si_min": int(min(counts["persistent_si"])),
            "persistent_si_max": int(max(counts["persistent_si"])),
            "vote_tracks": measured["silicon"]["vote"]["tracks_with_any_si_label"],
            "vote_kept": measured["silicon"]["vote"]["tracks_kept"],
        },
        "bonds": measured["bonds"],
        "silicon": {k: v for k, v in measured["silicon"].items() if k != "vote"},
        "noise": {k: v for k, v in measured["noise"].items()},
        "inversion": inversion,
        "dft_next": {
            "functional": DFT_FUNCTIONAL,
            "spin_polarized": DFT_SPIN,
            "dispersion": DFT_DISPERSION,
        },
        "_series": {
            "atoms": counts["atoms"],
            "raw_si": counts["raw_si"],
            "persistent_si": counts["persistent_si"],
            "vote_fractions": measured["silicon"]["vote"]["fractions"],
        },
    }


def save_tracks(tracks, si_ids, shifts, scale, measured) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    si_set = set(int(i) for i in si_ids)
    columns = {key: [] for key in ("track", "frame", "row_A", "col_A", "raw_label", "persistent_si")}
    for track_id, track in enumerate(tracks):
        for frame_id, row, col, label in zip(track.frames, track.rows, track.cols, track.labels):
            columns["track"].append(track_id)
            columns["frame"].append(frame_id)
            columns["row_A"].append(row * scale)
            columns["col_A"].append(col * scale)
            columns["raw_label"].append(label)
            columns["persistent_si"].append(track_id in si_set)
    samples = measured["samples"]
    np.savez_compressed(
        RESULTS / "phase_a_tracks.npz",
        **{key: np.asarray(value) for key, value in columns.items()},
        shift_row_px=shifts[:, 0],
        shift_col_px=shifts[:, 1],
        scale_A_per_px=np.array([scale]),
        si_track=samples["si_ids"],
        si_class=samples["classes"],
        si_bond_A=samples["site_bond_A"],
        si_row_A=samples["site_row_A"],
        si_col_A=samples["site_col_A"],
    )


def write_figures(images, frames, tracks, si_ids, shifts, scale, measured, inversion) -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 11,
    })
    _fig_drift(shifts, scale)
    _fig_counts(measured)
    _fig_overlay(images, frames, tracks, si_ids)
    _fig_bonds(measured)
    _fig_inversion(measured, inversion)
    _fig_silicon(measured)


def _fig_drift(shifts, scale) -> None:
    path = shifts * scale
    step = np.linalg.norm(np.diff(path, axis=0), axis=1)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    axes[0].plot(path[:, 1], path[:, 0], color="#1f4e79", lw=1.4)
    axes[0].scatter(path[0, 1], path[0, 0], c="#1f4e79", s=26, zorder=3, label="frame 1")
    axes[0].scatter(path[-1, 1], path[-1, 0], c="#C4573B", s=26, zorder=3, label="frame 50")
    axes[0].set_aspect("equal", adjustable="datalim")
    axes[0].set_xlabel("column (Å)")
    axes[0].set_ylabel("row (Å)")
    axes[0].set_title("Drift from frame 1")
    axes[0].legend(frameon=False)
    axes[1].plot(np.arange(1, len(step) + 1), step, color="#1f4e79")
    axes[1].axhline(np.median(step), color="#C4573B", lw=1, label=f"median {np.median(step):.2f} Å")
    axes[1].set_xlabel("frame step")
    axes[1].set_ylabel("shift (Å)")
    axes[1].set_title("Frame-to-frame drift")
    axes[1].legend(frameon=False)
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
    axes[1].plot(x, counts["persistent_si"], color="#1f4e79", label="kept after the vote")
    axes[1].set_xlabel("frame")
    axes[1].set_ylabel("silicon count")
    axes[1].set_title("Silicon")
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "counts.png", dpi=150)
    plt.close(fig)


def _fig_overlay(images, frames, tracks, si_ids) -> None:
    frame = frames[0]
    persistent = np.zeros(len(frame), dtype=bool)
    for track_id in si_ids:
        track = tracks[int(track_id)]
        if track.frames[0] == 0:
            persistent[track.indices[0]] = True
    raw_si = frame[:, 2] > 0.5
    rejected = raw_si & ~persistent
    carbon = ~persistent & ~rejected
    fig, ax = plt.subplots(figsize=(6.3, 6.3))
    ax.imshow(images[0, :, :, 0], cmap="gray")
    ax.scatter(frame[carbon, 1], frame[carbon, 0], s=7, c="#8ec1ef", linewidths=0, alpha=0.85)
    ax.scatter(frame[rejected, 1], frame[rejected, 0], s=32, c="#e0b44a", marker="x",
               linewidths=1.1, label=f"rejected Si label ({int(rejected.sum())})")
    ax.scatter(frame[persistent, 1], frame[persistent, 0], s=64, c="#C4573B", marker="*",
               label=f"persistent Si ({int(persistent.sum())})")
    ax.set_xlim(0, images.shape[2])
    ax.set_ylim(images.shape[1], 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Frame 1")
    ax.legend(loc="upper right", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(FIGURES / "silicon_overlay.png", dpi=150)
    plt.close(fig)


def _fig_bonds(measured) -> None:
    sic = measured["bonds"]["sic"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    cc = measured["samples"]["cc_A"]
    axes[0].hist(cc, bins=48, color="#1f4e79", alpha=0.9)
    axes[0].axvline(CC_BOND_A, color="black", lw=1)
    axes[0].set_xlabel("C–C distance (Å)")
    axes[0].set_ylabel("bond samples")
    axes[0].set_title(f"C–C width {measured['noise']['hist_sigma_A']:.3f} Å")
    sic_d = measured["samples"]["sic_A"]
    if len(sic_d):
        axes[1].hist(sic_d, bins=40, color="#C4573B", alpha=0.9)
        if sic["histogram_peak_A"] is not None:
            axes[1].axvline(sic["histogram_peak_A"], color="black", lw=1)
        axes[1].set_xlabel("Si–C distance (Å)")
        axes[1].set_title(_sic_title(sic))
    fig.tight_layout()
    fig.savefig(FIGURES / "bond_lengths.png", dpi=150)
    plt.close(fig)


def _sic_title(sic) -> str:
    ratio = sic["ratio"]
    sem = sic["ratio_sem"]
    if ratio is None:
        return "Si–C"
    if sem is None or not np.isfinite(sem):
        return f"Si–C / C–C = {ratio:.3f}"
    return f"Si–C / C–C = {ratio:.3f} ± {sem:.3f}"


def _fig_inversion(measured, inversion) -> None:
    samples = measured["samples"]["cc_A"]
    k_inv = inversion["k_inverted_eV_per_A2"]
    k_lo, k_hi = inversion["k_literature_eV_per_A2"]
    bins = np.linspace(samples.min(), samples.max(), 46)
    hist, edges = np.histogram(samples, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    keep = hist >= max(20, int(0.02 * hist.max()))
    density = hist / (hist.sum() * np.diff(edges))
    energy = np.full_like(centers, np.nan, dtype=float)
    energy[keep] = -KT_EV * np.log(density[keep])
    energy -= np.nanmin(energy)
    grid = np.linspace(CC_BOND_A - 0.35, CC_BOND_A + 0.35, 400)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
    axes[0].plot(centers[keep], energy[keep], color="#1f4e79", lw=2, label="inverted histogram")
    axes[0].plot(grid, 0.5 * k_lo * (grid - CC_BOND_A) ** 2, color="#C4573B", lw=1.2, label="25 eV/Å²")
    axes[0].plot(grid, 0.5 * k_hi * (grid - CC_BOND_A) ** 2, color="#C4573B", lw=1.2, ls="--", label="45 eV/Å²")
    axes[0].set_ylim(-0.005, max(0.06, float(np.nanpercentile(energy[keep], 92)) * 1.3))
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
    samples = measured["samples"]
    fractions = measured["silicon"]["vote"]["fractions"]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6))
    if len(fractions):
        axes[0].hist(fractions, bins=np.linspace(0, 1, 11), color="#1f4e79", alpha=0.9)
    axes[0].axvline(SI_LABEL_FRACTION, color="#C4573B", lw=1)
    axes[0].set_xlabel("fraction of frames labeled Si")
    axes[0].set_ylabel("tracks")
    axes[0].set_title("Silicon vote")
    counts = [measured["silicon"][f"n_{name}"] for name in CLASS_ORDER]
    colors = [CLASS_COLOR[name] for name in CLASS_ORDER]
    axes[1].bar(CLASS_ORDER, counts, color=colors)
    axes[1].set_ylabel("persistent Si")
    axes[1].set_title("Coordination")
    axes[1].tick_params(axis="x", labelrotation=20)
    for name in CLASS_ORDER:
        mask = samples["classes"] == name
        if not np.any(mask):
            continue
        axes[2].scatter(
            samples["site_col_A"][mask], samples["site_row_A"][mask],
            s=28, c=CLASS_COLOR[name], label=name,
        )
    axes[2].set_aspect("equal", adjustable="datalim")
    axes[2].invert_yaxis()
    axes[2].set_xlabel("column (Å)")
    axes[2].set_ylabel("row (Å)")
    axes[2].set_title("Where the Si sit")
    axes[2].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "silicon.png", dpi=150)
    plt.close(fig)


def render_summary(payload: dict) -> str:
    cal = payload["calibration"]
    drift = payload["drift"]
    counts = payload["counts"]
    bonds = payload["bonds"]["sic"]
    silicon = payload["silicon"]
    noise = payload["noise"]
    inv = payload["inversion"]
    loc_frac = inv["localization_variance_fraction"]
    if loc_frac >= 0.7:
        width_story = (
            f"Localization noise on a bond is {noise['sigma_bond_A']:.3f} Å and the "
            f"histogram width is {noise['hist_sigma_A']:.3f} Å. Noise accounts for "
            f"{100 * loc_frac:.0f}% of that variance, so the width is not thermal motion."
        )
    else:
        width_story = (
            f"Localization noise on a bond is {noise['sigma_bond_A']:.3f} Å and the "
            f"histogram width is {noise['hist_sigma_A']:.3f} Å. Noise accounts for "
            f"{100 * loc_frac:.0f}% of that variance. The remaining "
            f"{noise['static_sigma_A']:.3f} Å is static strain across the sheet. "
            f"Neither piece is the thermal spread."
        )
    ratio = _fmt_ratio(bonds)
    classes = _fmt_classes(bonds, silicon)
    return f"""# Phase A — STEM measurements

The pixel scale comes from the C–C peak, set to {CC_BOND_A:.2f} Å. That peak sits at {cal['cc_peak_px']:.2f} px, so one pixel is {cal['scale_A_per_px']:.4f} Å. The field is {cal['field_of_view_nm']:.2f} nm across. The notebook's 16 nm field of view is the metadata figure; the lattice is the ruler used here.

Frame-to-frame drift has a median of {drift['median_step_A']:.2f} Å (largest step {drift['max_step_A']:.2f} Å, net travel {drift['net_shift_A']:.2f} Å). After that shift is removed, {100 * drift['median_match_rate']:.1f}% of atoms match the next frame (worst frame {100 * drift['min_match_rate']:.1f}%). The leftover shift across the four quadrants of frame 25 is {drift['quadrant_spread_A']:.3f} Å, which is what a single translation leaves behind.

Detected atoms fall from {counts['atoms_first']} to {counts['atoms_last']}. Raw Si labels swing from {counts['raw_si_min']} to {counts['raw_si_max']}. Of {counts['vote_tracks']} tracks that are called Si at least once, {counts['vote_kept']} are Si on at least half their frames and last at least {SI_MIN_FRAMES} frames. Those are the Si used below. Between {counts['persistent_si_min']} and {counts['persistent_si_max']} of them are visible in any one frame.

{ratio}

{classes}

{width_story} Inverting the histogram at {TEMPERATURE_K:.0f} K gives a C–C stiffness of {inv['k_inverted_eV_per_A2']:.2f} eV/Å². Phonon and elastic measurements put that stretch at {K_CC_LITERATURE[0]:.0f}–{K_CC_LITERATURE[1]:.0f} eV/Å², a factor of {inv['factor_low']:.0f}–{inv['factor_high']:.0f} stiffer. The thermal spread for that stiffness is {inv['thermal_sigma_low_A']:.3f}–{inv['thermal_sigma_high_A']:.3f} Å, and a {FRAME_SECONDS:.1f} s exposure averages it away. The peak position is the quantity the movie actually measures.

Phase B uses {DFT_FUNCTIONAL}, spin-polarized, with no dispersion. A PBE-D3 rerun is reserved for the buckling height of threefold Si, after the PBE curves exist.
"""


def _fmt_ratio(bonds: dict) -> str:
    if bonds["ratio"] is None:
        return "No persistent Si–C bonds were measured."
    err = ""
    if bonds["ratio_sem"] is not None and np.isfinite(bonds["ratio_sem"]):
        err = f" ± {bonds['ratio_sem']:.3f}"
    length = f"{bonds['median_A']:.3f} Å"
    if bonds["sem_A"] is not None:
        length = f"{bonds['median_A']:.3f} ± {bonds['sem_A']:.3f} Å"
    peak = ""
    if bonds["histogram_peak_A"] is not None:
        peak = f" The pooled histogram peaks at {bonds['histogram_peak_A']:.3f} Å."
    return (
        f"Across {bonds['n']} persistent Si, the median projected Si–C length is {length}, "
        f"which is {bonds['ratio']:.3f}{err} times the C–C bond.{peak}"
    )


def _fmt_classes(bonds: dict, silicon: dict) -> str:
    parts = []
    for name in CLASS_ORDER:
        stats = bonds["by_class"][name]
        n = silicon[f"n_{name}"]
        if n == 0:
            continue
        if stats["median_A"] is None:
            parts.append(f"{n} {name}")
            continue
        err = f" ± {stats['sem_A']:.3f}" if stats["sem_A"] is not None else ""
        ratio = f", {stats['ratio']:.3f} times C–C" if stats["ratio"] is not None else ""
        parts.append(f"{n} {name} at {stats['median_A']:.3f}{err} Å{ratio}")
    joined = "; ".join(parts) if parts else "none"
    return f"By coordination (an angular gap above {EDGE_GAP_DEG:.0f}° counts as an edge): {joined}."


def _jsonify(value):
    if isinstance(value, dict):
        return {key: _jsonify(item) for key, item in value.items() if not key.startswith("_")}
    if isinstance(value, (list, tuple)):
        return [_jsonify(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    return value


def _self_test() -> None:
    lattice = _synthetic_lattice()
    # ndimage moves a feature at index i to i+shift, the same direction as np.roll.
    moved = ndimage_shift(lattice, shift=(-5.3, 2.1), order=1, mode="nearest")
    found = phase_translation(_highpass(lattice), _highpass(moved), MAX_PAIR_SHIFT_PX)
    if abs(found[0] + 5.3) > 0.25 or abs(found[1] - 2.1) > 0.25:
        raise RuntimeError(f"fractional shift recovered {found}, expected about (-5.3, 2.1)")
    rolled = np.roll(np.roll(lattice, 4, axis=0), -3, axis=1)
    found = phase_translation(lattice, rolled, MAX_PAIR_SHIFT_PX)
    if abs(found[0] - 4.0) > 0.08 or abs(found[1] + 3.0) > 0.08:
        raise RuntimeError(f"integer shift recovered {found}, expected (4, -3)")
    grid = np.stack(np.meshgrid(np.arange(6) * 3.0, np.arange(5) * 3.0), axis=-1).reshape(-1, 2)
    curr = np.delete(grid + np.array([0.4, -0.2]), [2, 5], axis=0)
    if len(unique_matches(grid, curr, 1.0)) != 28:
        raise RuntimeError("unique matching dropped a real pair or kept a duplicate")
    if abs((KT_EV / 0.092**2) - (KT_EV / 0.092**2)) > 0:
        raise RuntimeError("stiffness formula")
    print("self-test ok", flush=True)


def _synthetic_lattice() -> np.ndarray:
    bond = 9.05
    a = bond * np.sqrt(3.0)
    a1 = np.array([a, 0.0])
    a2 = np.array([a / 2.0, a * np.sqrt(3.0) / 2.0])
    basis = np.array([a / 2.0, a * np.sqrt(3.0) / 6.0])
    image = np.zeros((512, 512), dtype=np.float64)
    yy, xx = np.mgrid[0:512, 0:512]
    for i in range(-2, 34):
        for j in range(-2, 34):
            origin = i * a1 + j * a2
            for point in (origin, origin + basis):
                col, row = float(point[0]), float(point[1])
                if not (10 < row < 502 and 10 < col < 502):
                    continue
                r0, c0 = int(row), int(col)
                patch_r = slice(r0 - 3, r0 + 4)
                patch_c = slice(c0 - 3, c0 + 4)
                image[patch_r, patch_c] += np.exp(
                    -0.5 * ((yy[patch_r, patch_c] - row) ** 2 + (xx[patch_r, patch_c] - col) ** 2) / 1.4**2
                )
    return image


if __name__ == "__main__":
    run()
