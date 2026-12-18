"""Step 1: Affine-calibrated, strip-registered 50-frame STEM patch dataset & strain SNR probe.

Builds:
  1. Per-frame 2x2 affine calibration (removing the ~5.5% x/y scan distortion).
  2. 16-strip horizontal row registration chaining all 50 frames to frame 0.
  3. Confirmed Si tracks (clustered into distinct physical sites for leak-free train/test split).
  4. Real STEM defect patches (3-fold Si, 2-fold edge Si, 4-fold Si, 5-7 carbon defects, bulk C).
  5. Stacked 3-fold Si radial strain field u_r(r) with shell-by-shell SEM vs. MACE/DFT.

Outputs:
  ladder/patches.json
  results/figures/ladder_step1_patches.png
"""

from __future__ import annotations

import json
import math
from collections import defaultdict, deque
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import polar
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "ladder"
FIG_DIR = ROOT / "results" / "figures"

CC_IDEAL = 1.42  # Å
CC_CUTOFF = 1.823  # Å (1st/2nd shell valley for C-C)
SIC_TOPO_CUTOFF = 2.15  # Å (true 1st/2nd shell valley for Si-C, ~2.6 Å is 2nd shell)
N_STRIPS = 16
PATCH_RADIUS = 5.6  # Å (~3 shells around defect center)
FREE_RADIUS = 3.2  # Å (interior atoms relaxed during inverse fitting; outer ring pinned)


def load_frames() -> list[np.ndarray]:
    raw = np.load(DATA_DIR / "3DStack13-1-coord.npy", allow_pickle=True).item()
    return [np.asarray(raw[i], dtype=np.float64) for i in range(len(raw))]


def fit_frame_affine(xy_px: np.ndarray) -> tuple[np.ndarray, dict]:
    """Fit symmetric 2x2 stretch S (px -> Å) enforcing 60-deg honeycomb with r_CC = 1.42 Å."""
    tree = cKDTree(xy_px)
    pairs = tree.query_pairs(r=11.5, output_type="ndarray")
    diffs = xy_px[pairs[:, 1]] - xy_px[pairs[:, 0]]
    dists = np.linalg.norm(diffs, axis=1)
    mask = (dists > 6.5) & (dists < 11.5)
    vecs = diffs[mask]
    # Fold into [0, pi) using y >= 0 so arctan2(y, x) spans [0, pi)
    flip = (vecs[:, 1] < 0) | ((vecs[:, 1] == 0) & (vecs[:, 0] < 0))
    vecs[flip] *= -1
    angles = np.arctan2(vecs[:, 1], vecs[:, 0])  # [0, pi)
    # 6-fold dominant lattice axis (modulo pi/3)
    z6 = np.mean(np.exp(1j * 6.0 * angles))
    theta0 = (np.angle(z6) / 6.0) % (math.pi / 3.0)

    # Cluster into 3 bond axes separated by pi/3, all in [0, pi)
    e_obs = []
    u_ideal = []
    for k in range(3):
        target = theta0 + k * (math.pi / 3.0)
        d_ang = (angles - target + math.pi / 2.0) % math.pi - math.pi / 2.0
        sel = np.abs(d_ang) < math.radians(15.0)
        if sel.sum() < 20:
            raise RuntimeError(f"Too few bonds in cluster {k}: {sel.sum()}")
        # Align signs of vectors in cluster near target direction before taking median
        u_dir = np.array([math.cos(target), math.sin(target)])
        sub = vecs[sel].copy()
        neg = (sub @ u_dir) < 0
        sub[neg] *= -1
        e_obs.append(np.median(sub, axis=0))
        u_ideal.append(CC_IDEAL * u_dir)

    E = np.stack(e_obs, axis=1)  # (2, 3)
    U = np.stack(u_ideal, axis=1)  # (2, 3)
    A = U @ np.linalg.pinv(E)  # A @ e_obs ≈ u_ideal
    # Polar decomposition A = R @ S; S removes aspect/shear while preserving image row/col axes
    _, S = polar(A)
    eigvals = np.sort(np.linalg.eigvalsh(S))
    info = {
        "S": S.tolist(),
        "scale_row_A_per_px": float(S[0, 0]),
        "scale_col_A_per_px": float(S[1, 1]),
        "shear_A_per_px": float(S[0, 1]),
        "aspect_ratio": float(eigvals[1] / eigvals[0]),
        "theta0_deg": float(math.degrees(theta0)),
    }
    return S, info


def calibrate_frames(frames: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray], dict]:
    """Calibrate every frame to undistorted Å coordinates using per-frame symmetric S."""
    S_list, infos = [], []
    xy_cal = []
    species = []
    for f in frames:
        c_mask = f[:, 2] == 0
        S, info = fit_frame_affine(f[c_mask, :2])
        S_list.append(S)
        infos.append(info)
        xy_cal.append((S @ f[:, :2].T).T)
        species.append(f[:, 2].astype(int))

    S_med = np.median(np.stack(S_list, axis=0), axis=0)
    aspects = [i["aspect_ratio"] for i in infos]
    row_scales = [i["scale_row_A_per_px"] for i in infos]
    col_scales = [i["scale_col_A_per_px"] for i in infos]
    summary = {
        "median_S": S_med.tolist(),
        "row_scale_median_A_px": float(np.median(row_scales)),
        "row_scale_std_A_px": float(np.std(row_scales)),
        "col_scale_median_A_px": float(np.median(col_scales)),
        "col_scale_std_A_px": float(np.std(col_scales)),
        "aspect_ratio_median": float(np.median(aspects)),
        "aspect_ratio_std": float(np.std(aspects)),
    }
    return xy_cal, species, summary


def strip_shift_pair(prev_xy: np.ndarray, curr_xy: np.ndarray) -> tuple[np.ndarray, float]:
    """16-strip horizontal registration from prev_xy to curr_xy in Å."""
    tree = cKDTree(curr_xy)
    r_min = min(prev_xy[:, 0].min(), curr_xy[:, 0].min())
    r_max = max(prev_xy[:, 0].max(), curr_xy[:, 0].max())
    edges = np.linspace(r_min, r_max, N_STRIPS + 1)

    coarse = np.linspace(-1.25, 1.25, 17)  # step ~0.156 Å (~1 px)
    fine = np.linspace(-0.18, 0.18, 9)  # step 0.045 Å (~0.28 px)
    tol = 0.28  # Å (~1.8 px)

    centers, shifts = [], []
    for k in range(N_STRIPS):
        lo, hi = edges[k], edges[k + 1]
        sel = (prev_xy[:, 0] >= lo) & (prev_xy[:, 0] <= hi)
        pts = prev_xy[sel]
        if len(pts) < 15:
            continue
        best_n, best_s = -1, np.zeros(2)
        for dr in coarse:
            for dc in coarse:
                d, _ = tree.query(pts + [dr, dc], distance_upper_bound=tol)
                cnt = int(np.isfinite(d).sum())
                if cnt > best_n:
                    best_n, best_s = cnt, np.array([dr, dc])
        # Refine
        b0 = best_s.copy()
        for dr in fine:
            for dc in fine:
                cand = b0 + [dr, dc]
                d, _ = tree.query(pts + cand, distance_upper_bound=tol)
                cnt = int(np.isfinite(d).sum())
                if cnt > best_n:
                    best_n, best_s = cnt, cand
        if best_n / len(pts) >= 0.40:
            # Fine residual median update
            d, idx = tree.query(pts + best_s, distance_upper_bound=tol)
            good = np.isfinite(d)
            if good.sum() >= 10:
                best_s = np.median(curr_xy[idx[good]] - pts[good], axis=0)
            centers.append(0.5 * (lo + hi))
            shifts.append(best_s)

    if not centers:
        return np.zeros_like(prev_xy), 0.0

    centers_arr = np.array(centers)
    shifts_arr = np.array(shifts)
    sr = np.interp(prev_xy[:, 0], centers_arr, shifts_arr[:, 0])
    sc = np.interp(prev_xy[:, 0], centers_arr, shifts_arr[:, 1])
    field = np.column_stack([sr, sc])
    d_final, _ = tree.query(prev_xy + field, distance_upper_bound=0.45)
    match_rate = float(np.isfinite(d_final).mean())
    return field, match_rate


def register_all_frames(xy_cal: list[np.ndarray]) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
    """Chain strip shifts so every frame is in frame-0 coordinates, and keep pairwise shifts."""
    n = len(xy_cal)
    pair_fields = []
    match_rates = []
    registered = [xy_cal[0].copy()]
    # Keep track of cumulative shift as a function of row in frame t
    for t in range(1, n):
        field, mr = strip_shift_pair(xy_cal[t - 1], xy_cal[t])
        pair_fields.append(field)
        match_rates.append(mr)
        # Estimate cumulative shift at prev positions: prev_raw - prev_reg
        cum_prev = xy_cal[t - 1] - registered[-1]
        # Shift from frame 0 to curr at each prev atom is cum_prev + field
        row_prev = xy_cal[t - 1][:, 0] + field[:, 0]
        cum_curr_at_prev = cum_prev + field
        order = np.argsort(row_prev)
        # Smooth with binned median over 16 strips to avoid noise amplification
        r_sorted = row_prev[order]
        c_sorted = cum_curr_at_prev[order]
        bins = np.linspace(r_sorted[0], r_sorted[-1], N_STRIPS + 1)
        bc, bval = [], []
        for k in range(N_STRIPS):
            m = (r_sorted >= bins[k]) & (r_sorted <= bins[k + 1])
            if m.sum() >= 5:
                bc.append(float(np.median(r_sorted[m])))
                bval.append(np.median(c_sorted[m], axis=0))
        bc_arr = np.array(bc)
        bval_arr = np.array(bval)
        curr_r = xy_cal[t][:, 0]
        cum_r = np.interp(curr_r, bc_arr, bval_arr[:, 0])
        cum_c = np.interp(curr_r, bc_arr, bval_arr[:, 1])
        registered.append(xy_cal[t] - np.column_stack([cum_r, cum_c]))
    return registered, pair_fields, match_rates


def build_si_tracks(
    xy_cal: list[np.ndarray],
    species: list[np.ndarray],
    pair_fields: list[np.ndarray],
    registered: list[np.ndarray],
    tol_A: float = 0.40,
) -> tuple[dict[tuple[int, int], int], list[dict]]:
    """Link confirmed Si atoms across consecutive frames into distinct physical site tracks."""
    # Map (t, idx) -> track_id via union-find across consecutive matches
    parent: dict[tuple[int, int], tuple[int, int]] = {}

    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    confirmed_nodes = set()
    for t in range(len(xy_cal) - 1):
        si_prev = np.where(species[t] == 1)[0]
        si_curr = np.where(species[t + 1] == 1)[0]
        if len(si_prev) == 0 or len(si_curr) == 0:
            continue
        pred = xy_cal[t][si_prev] + pair_fields[t][si_prev]
        tree = cKDTree(xy_cal[t + 1][si_curr])
        d, nn = tree.query(pred, distance_upper_bound=tol_A)
        for k, dist in enumerate(d):
            if np.isfinite(dist):
                a = (t, int(si_prev[k]))
                b = (t + 1, int(si_curr[int(nn[k])]))
                confirmed_nodes.add(a)
                confirmed_nodes.add(b)
                parent.setdefault(a, a)
                parent.setdefault(b, b)
                union(a, b)

    # Group into tracks
    groups = defaultdict(list)
    for node in sorted(confirmed_nodes):
        groups[find(node)].append(node)

    # Also merge tracks that appear at nearly the same registered frame-0 position (within 1.5 Å)
    # (handles a 1-2 frame blink without letting the same physical site leak between train and test)
    raw_tracks = []
    for nodes in groups.values():
        reg_pts = np.array([registered[t][i] for t, i in nodes])
        raw_tracks.append({
            "nodes": sorted(nodes),
            "center_reg": np.median(reg_pts, axis=0),
        })

    # Greedy spatial clustering of track centers within 1.8 Å into physical site IDs
    site_parent = list(range(len(raw_tracks)))

    def sfind(x):
        while site_parent[x] != x:
            site_parent[x] = site_parent[site_parent[x]]
            x = site_parent[x]
        return x

    for i in range(len(raw_tracks)):
        for j in range(i + 1, len(raw_tracks)):
            if np.linalg.norm(raw_tracks[i]["center_reg"] - raw_tracks[j]["center_reg"]) < 1.8:
                ri, rj = sfind(i), sfind(j)
                if ri != rj:
                    site_parent[rj] = ri

    merged = defaultdict(list)
    for i, tr in enumerate(raw_tracks):
        merged[sfind(i)].extend(tr["nodes"])

    node_to_site = {}
    sites = []
    for sid, nodes in enumerate(sorted(merged.values(), key=lambda ns: -len(ns))):
        nodes = sorted(set(nodes))
        reg_pts = np.array([registered[t][i] for t, i in nodes])
        frames_list = sorted(set(t for t, _ in nodes))
        sites.append({
            "site_id": sid,
            "n_obs": len(nodes),
            "frames": frames_list,
            "center_reg_A": np.median(reg_pts, axis=0).tolist(),
            "nodes": nodes,
        })
        for nd in nodes:
            node_to_site[nd] = sid

    return node_to_site, sites


def max_angular_gap_deg(center: np.ndarray, nbrs: np.ndarray) -> float:
    if len(nbrs) < 2:
        return 360.0
    ang = np.sort(np.arctan2(nbrs[:, 1] - center[1], nbrs[:, 0] - center[0]))
    gaps = np.diff(np.append(ang, ang[0] + 2 * math.pi))
    return float(np.degrees(gaps.max()))


def find_carbon_rings(xy: np.ndarray, sp: np.ndarray) -> list[list[int]]:
    """Find chordless 5- and 7-membered carbon rings in the C-C bond graph."""
    c_idx = np.where(sp == 0)[0]
    c_xy = xy[c_idx]
    tree = cKDTree(c_xy)
    pairs = tree.query_pairs(r=CC_CUTOFF, output_type="ndarray")
    adj: dict[int, set[int]] = defaultdict(set)
    for u, v in pairs:
        au, av = int(c_idx[u]), int(c_idx[v])
        adj[au].add(av)
        adj[av].add(au)

    # For each edge (u, v), BFS shortest path without edge (u, v) gives smallest cycle(s)
    rings_set = set()
    for u in adj:
        if len(adj[u]) != 3:
            continue
        for v in adj[u]:
            if v < u or len(adj[v]) != 3:
                continue
            # BFS from u to v avoiding direct edge (u, v), max depth 6 (for 7-ring)
            dist = {u: 0}
            parents: dict[int, list[int]] = {u: []}
            q = deque([u])
            found_len = None
            while q:
                cur = q.popleft()
                d = dist[cur]
                if found_len is not None and d >= found_len:
                    continue
                if d >= 6:
                    continue
                for nxt in adj[cur]:
                    if cur == u and nxt == v:
                        continue
                    if nxt == v:
                        found_len = d + 1
                        parents.setdefault(v, []).append(cur)
                    elif nxt not in dist:
                        dist[nxt] = d + 1
                        parents[nxt] = [cur]
                        q.append(nxt)
                    elif dist[nxt] == d + 1:
                        parents[nxt].append(cur)
            if found_len in (4, 6):  # cycle length = found_len + 1 = 5 or 7
                # Reconstruct one shortest path
                path = [v]
                cur = v
                while cur != u:
                    cur = parents[cur][0]
                    path.append(cur)
                if len(path) in (5, 7):
                    # Verify all atoms have degree 3 (interior ring, not a hole edge!)
                    if all(len(adj[a]) == 3 for a in path):
                        # Verify polygon area is reasonable (not wrapping around a hole)
                        pts = xy[path]
                        # Check no long edges & roughly convex / small radius
                        ctr = pts.mean(axis=0)
                        if np.linalg.norm(pts - ctr, axis=1).max() < 2.2:
                            key = tuple(sorted(path))
                            rings_set.add((len(path), key))
    return [(length, list(nodes)) for length, nodes in sorted(rings_set)]


def extract_patch(
    xy: np.ndarray,
    sp: np.ndarray,
    center: np.ndarray,
    radius: float = PATCH_RADIUS,
    free_radius: float = FREE_RADIUS,
    center_idx: int | None = None,
) -> dict:
    dists = np.linalg.norm(xy - center, axis=1)
    idx = np.where(dists <= radius)[0]
    # Put center_idx first if provided
    if center_idx is not None and center_idx in idx:
        idx = np.concatenate([[center_idx], idx[idx != center_idx]])
    rel = xy[idx] - center
    d_sel = np.linalg.norm(rel, axis=1)
    free_mask = d_sel <= free_radius
    return {
        "n_atoms": int(len(idx)),
        "n_free": int(free_mask.sum()),
        "n_fixed": int((~free_mask).sum()),
        "species": sp[idx].tolist(),
        "xy_A": np.round(rel, 5).tolist(),
        "free_mask": free_mask.tolist(),
        "global_idx": idx.tolist(),
    }


def analyze_stacked_si3(si3_patches: list[dict]) -> dict:
    """Rotate & mirror-align all clean 3-fold Si patches onto canonical axes and measure shell displacements."""
    aligned_pts = []
    bond_lengths_per_patch = []
    for p in si3_patches:
        xy = np.array(p["xy_A"])
        sp = np.array(p["species"])
        # Center atom is index 0 (Si)
        c_mask = sp == 0
        c_xy = xy[c_mask]
        d = np.linalg.norm(c_xy, axis=1)
        s1_idx = np.argsort(d)[:3]
        s1 = c_xy[s1_idx]
        if d[s1_idx].max() > SIC_TOPO_CUTOFF:
            continue
        bond_lengths_per_patch.append(d[s1_idx])
        # Compute best rotation angle putting the 3 shell-1 C atoms at 0, 120, 240 deg
        angs = np.arctan2(s1[:, 1], s1[:, 0])
        # Circular mean of 3*angle
        theta = np.angle(np.mean(np.exp(1j * 3.0 * angs))) / 3.0
        c, s = math.cos(-theta), math.sin(-theta)
        R = np.array([[c, -s], [s, c]])
        rot = (R @ c_xy.T).T
        aligned_pts.append(rot)

    # Ideal graphene honeycomb sites around an atom at (0, 0) with 1st neighbors at 0, 120, 240 deg
    # Basis vectors for graphene with bond length a_cc = 1.42 Å:
    a = CC_IDEAL
    a1 = np.array([1.5 * a, math.sqrt(3) / 2.0 * a])
    a2 = np.array([1.5 * a, -math.sqrt(3) / 2.0 * a])
    # Sublattice A at m*a1 + n*a2; sublattice B at A + (a, 0)
    ideal_sites = []
    for m in range(-4, 5):
        for n in range(-4, 5):
            pA = m * a1 + n * a2
            pB = pA + np.array([a, 0.0])
            for pt in (pA, pB):
                r = float(np.linalg.norm(pt))
                if 0.5 < r < 5.0:
                    ideal_sites.append((r, pt))
    # Group ideal sites by shell radius (rounded to 0.02 Å)
    shells_ideal = defaultdict(list)
    for r, pt in ideal_sites:
        shells_ideal[round(r, 2)].append(pt)

    shell_summary = []
    stacked_all = np.vstack(aligned_pts) if aligned_pts else np.zeros((0, 2))
    for r_ideal in sorted(shells_ideal.keys())[:5]:
        site_pts = np.array(shells_ideal[r_ideal])
        # For each patch, match each ideal site to nearest observed C atom within 0.55 Å
        obs_radii = []
        obs_vecs = []
        patch_means = []
        for rot in aligned_pts:
            tree = cKDTree(rot)
            d_match, nn = tree.query(site_pts, distance_upper_bound=0.55)
            good = np.isfinite(d_match)
            if good.sum() >= max(2, len(site_pts) - 1):
                matched = rot[nn[good]]
                r_m = np.linalg.norm(matched, axis=1)
                obs_radii.extend(r_m.tolist())
                obs_vecs.append(matched)
                patch_means.append(float(np.mean(r_m)))
        patch_means_arr = np.array(patch_means)
        # Also compute per-site (cluster) mean to avoid any frame correlation bias
        mean_r = float(np.mean(patch_means_arr)) if len(patch_means_arr) else float("nan")
        sem_r = (
            float(np.std(patch_means_arr, ddof=1) / math.sqrt(len(patch_means_arr)))
            if len(patch_means_arr) > 1
            else float("nan")
        )
        dr = mean_r - r_ideal
        shell_summary.append({
            "shell_ideal_r_A": float(r_ideal),
            "n_sites_in_shell": int(len(site_pts)),
            "n_patches_matched": int(len(patch_means_arr)),
            "mean_r_A": mean_r,
            "sem_r_A": sem_r,
            "radial_disp_dr_A": float(dr),
            "snr_sigma": float(dr / sem_r) if sem_r and np.isfinite(sem_r) and sem_r > 0 else 0.0,
        })

    return {
        "n_patches_stacked": len(aligned_pts),
        "shells": shell_summary,
        "stacked_xy_sample": stacked_all[:2000].tolist(),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    frames = load_frames()
    print(f"Loaded {len(frames)} frames.")

    xy_cal, species, cal_summary = calibrate_frames(frames)
    print(
        f"Affine calibration: row={cal_summary['row_scale_median_A_px']:.5f} Å/px, "
        f"col={cal_summary['col_scale_median_A_px']:.5f} Å/px, "
        f"aspect={cal_summary['aspect_ratio_median']:.4f} ± {cal_summary['aspect_ratio_std']:.4f}"
    )

    registered, pair_fields, match_rates = register_all_frames(xy_cal)
    print(
        f"16-strip registration: median match={np.median(match_rates)*100:.1f}%, "
        f"min={np.min(match_rates)*100:.1f}%, max={np.max(match_rates)*100:.1f}%"
    )

    node_to_site, sites = build_si_tracks(xy_cal, species, pair_fields, registered, tol_A=0.40)
    print(
        f"Confirmed Si: {len(node_to_site)} detections across {len(sites)} distinct physical sites "
        f"(longest site lasts {sites[0]['n_obs']} frames)"
    )

    # Check true Si-C radial distribution out to 3.5 Å for confirmed Si
    sic_dists_all = []
    si3_patches = []
    si2_patches = []
    si4_patches = []
    for t in range(len(xy_cal)):
        xy, sp = xy_cal[t], species[t]
        tree = cKDTree(xy)
        si_indices = np.where(sp == 1)[0]
        for idx in si_indices:
            if (t, int(idx)) not in node_to_site:
                continue
            sid = node_to_site[(t, int(idx))]
            # Find all C neighbors within 3.5 Å for RDF
            nbrs = tree.query_ball_point(xy[idx], r=3.5)
            c_nbrs = [j for j in nbrs if j != idx and sp[j] == 0]
            if not c_nbrs:
                continue
            d_c = np.linalg.norm(xy[c_nbrs] - xy[idx], axis=1)
            sic_dists_all.extend(d_c.tolist())

            # Bonded neighbors inside SIC_TOPO_CUTOFF (2.15 Å)
            bonded = [c_nbrs[k] for k in range(len(c_nbrs)) if d_c[k] <= SIC_TOPO_CUTOFF]
            d_bonded = [float(d_c[k]) for k in range(len(c_nbrs)) if d_c[k] <= SIC_TOPO_CUTOFF]
            n_b = len(bonded)
            gap = max_angular_gap_deg(xy[idx], xy[bonded]) if n_b >= 2 else 360.0

            # Also check how many atoms are in the surrounding patch
            patch = extract_patch(xy, sp, xy[idx], center_idx=int(idx))
            patch["frame"] = t
            patch["site_id"] = sid
            patch["n_bonded_C"] = n_b
            patch["bonded_dists_A"] = sorted(d_bonded)
            patch["max_gap_deg"] = round(gap, 2)
            # Check no other Si within 3.5 Å (isolated Si)
            other_si = [j for j in nbrs if j != idx and sp[j] == 1]
            patch["n_other_Si_3p5A"] = len(other_si)

            if n_b == 3 and gap < 155.0 and len(other_si) == 0 and patch["n_atoms"] >= 28:
                # Check all 3 C neighbors have >= 2 C neighbors of their own (interior 3-fold Si)
                ok_interior = True
                for cj in bonded:
                    cn = tree.query_ball_point(xy[cj], r=CC_CUTOFF)
                    c_of_c = [x for x in cn if x != cj and sp[x] == 0]
                    if len(c_of_c) < 2:
                        ok_interior = False
                        break
                patch["is_clean_interior"] = ok_interior
                patch["kind"] = "si3"
                si3_patches.append(patch)
            elif n_b == 2 and gap > 155.0 and len(other_si) == 0 and patch["n_atoms"] >= 15:
                patch["kind"] = "si2_edge"
                si2_patches.append(patch)
            elif n_b == 4 and gap < 130.0 and len(other_si) == 0 and patch["n_atoms"] >= 25:
                patch["kind"] = "si4"
                si4_patches.append(patch)

    clean_si3 = [p for p in si3_patches if p["is_clean_interior"]]
    print(
        f"Si patches (isolated, confirmed): "
        f"3-fold={len(si3_patches)} (clean interior={len(clean_si3)}, "
        f"distinct sites={len(set(p['site_id'] for p in clean_si3))}), "
        f"2-fold edge={len(si2_patches)} (distinct sites={len(set(p['site_id'] for p in si2_patches))}), "
        f"4-fold={len(si4_patches)}"
    )

    # Scan for 5-7 carbon topological defects across frames
    defect_57_patches = []
    bulk_patches = []
    for t in range(len(xy_cal)):
        xy, sp = xy_cal[t], species[t]
        rings = find_carbon_rings(xy, sp)
        r5 = [set(nodes) for ln, nodes in rings if ln == 5]
        r7 = [set(nodes) for ln, nodes in rings if ln == 7]
        # Adjacent 5-7 pairs share an edge (>= 2 atoms)
        used_centers = []
        for s5 in r5:
            for s7 in r7:
                if len(s5 & s7) >= 2:
                    all_nodes = sorted(s5 | s7)
                    ctr = xy[all_nodes].mean(axis=0)
                    if any(np.linalg.norm(ctr - uc) < 3.0 for uc in used_centers):
                        continue
                    patch = extract_patch(xy, sp, ctr)
                    # Pure carbon patch with good completeness
                    if sum(patch["species"]) == 0 and patch["n_atoms"] >= 32:
                        patch["frame"] = t
                        patch["kind"] = "c57"
                        patch["center_reg_A"] = registered[t][all_nodes].mean(axis=0).tolist()
                        defect_57_patches.append(patch)
                        used_centers.append(ctr)

        # Sample 2 clean bulk C patches per frame (far from edges and Si)
        if t % 2 == 0:
            tree = cKDTree(xy)
            c_idx = np.where(sp == 0)[0]
            rng = np.random.default_rng(1000 + t)
            rng.shuffle(c_idx)
            got = 0
            for ci in c_idx:
                if got >= 2:
                    break
                p = extract_patch(xy, sp, xy[ci], center_idx=int(ci))
                if sum(p["species"]) == 0 and p["n_atoms"] >= 36:
                    # Check all interior atoms have degree 3 and bond lengths near 1.42 Å
                    pts = np.array(p["xy_A"])
                    ftree = cKDTree(pts)
                    free_i = np.where(p["free_mask"])[0]
                    ok = True
                    for fi in free_i:
                        d_f, _ = ftree.query(pts[fi], k=4)
                        if not (1.15 < d_f[1] and d_f[3] < 1.72 and d_f[3] / d_f[1] < 1.35):
                            ok = False
                            break
                    if ok:
                        p["frame"] = t
                        p["kind"] = "bulk_c"
                        bulk_patches.append(p)
                        got += 1

    print(f"Pure-C patches: 5-7 defects={len(defect_57_patches)}, bulk controls={len(bulk_patches)}")

    # Analyze stacked 3-fold Si strain field
    stack_info = analyze_stacked_si3(clean_si3)
    print("\nStacked 3-fold Si radial strain field (vs. ideal 1.42 Å graphene):")
    for sh in stack_info["shells"]:
        print(
            f"  Shell r_ideal={sh['shell_ideal_r_A']:.2f} Å ({sh['n_sites_in_shell']} sites, "
            f"{sh['n_patches_matched']} patches): "
            f"obs={sh['mean_r_A']:.4f} ± {sh['sem_r_A']:.4f} Å  "
            f"Δr={sh['radial_disp_dr_A']:+.4f} Å  (SNR={sh['snr_sigma']:+.1f}σ)"
        )

    # Also compute site-averaged (one average per physical site!) so repeated frames aren't double-counted
    by_site = defaultdict(list)
    for p in clean_si3:
        by_site[p["site_id"]].append(p)
    site_r1 = [float(np.mean([np.mean(p["bonded_dists_A"]) for p in plist])) for plist in by_site.values()]
    print(
        f"\nClean 3-fold Si (site-level, N_sites={len(site_r1)}): "
        f"mean r_proj = {np.mean(site_r1):.4f} ± {np.std(site_r1, ddof=1)/math.sqrt(len(site_r1)):.4f} Å "
        f"(median={np.median(site_r1):.4f} Å)"
    )

    by_site_edge = defaultdict(list)
    for p in si2_patches:
        by_site_edge[p["site_id"]].append(p)
    site_r1_edge = [float(np.mean([np.mean(p["bonded_dists_A"]) for p in plist])) for plist in by_site_edge.values()]
    if len(site_r1_edge) > 1:
        print(
            f"2-fold edge Si (site-level, N_sites={len(site_r1_edge)}, cutoff=2.15 Å): "
            f"mean r_proj = {np.mean(site_r1_edge):.4f} ± {np.std(site_r1_edge, ddof=1)/math.sqrt(len(site_r1_edge)):.4f} Å "
            f"(median={np.median(site_r1_edge):.4f} Å)"
        )

    # Leak-free Train / Test split by physical site_id (70/30 split stratified by site)
    si3_site_ids = sorted(by_site.keys())
    si2_site_ids = sorted(by_site_edge.keys())
    train_si3_sites = set(si3_site_ids[: max(1, int(round(0.7 * len(si3_site_ids))))])
    train_si2_sites = set(si2_site_ids[: max(1, int(round(0.7 * len(si2_site_ids))))])

    for p in clean_si3:
        p["split"] = "train" if p["site_id"] in train_si3_sites else "test"
    for p in si2_patches:
        p["split"] = "train" if p["site_id"] in train_si2_sites else "test"
    for p in defect_57_patches:
        p["split"] = "train" if p["frame"] < 35 else "test"
    for p in bulk_patches:
        p["split"] = "train" if p["frame"] < 35 else "test"

    payload = {
        "calibration": cal_summary,
        "registration": {
            "n_strips": N_STRIPS,
            "match_rate_median": float(np.median(match_rates)),
            "match_rate_min": float(np.min(match_rates)),
            "match_rate_max": float(np.max(match_rates)),
        },
        "counts": {
            "confirmed_si_detections": len(node_to_site),
            "distinct_si_sites": len(sites),
            "clean_si3_patches": len(clean_si3),
            "clean_si3_sites": len(si3_site_ids),
            "clean_si3_train": sum(1 for p in clean_si3 if p["split"] == "train"),
            "clean_si3_test": sum(1 for p in clean_si3 if p["split"] == "test"),
            "si2_edge_patches": len(si2_patches),
            "si2_edge_sites": len(si2_site_ids),
            "si2_edge_train": sum(1 for p in si2_patches if p["split"] == "train"),
            "si2_edge_test": sum(1 for p in si2_patches if p["split"] == "test"),
            "si4_patches": len(si4_patches),
            "c57_patches": len(defect_57_patches),
            "bulk_c_patches": len(bulk_patches),
        },
        "site_stats": {
            "si3_mean_r_proj_A": float(np.mean(site_r1)) if site_r1 else None,
            "si3_sem_r_proj_A": float(np.std(site_r1, ddof=1) / math.sqrt(len(site_r1))) if len(site_r1) > 1 else None,
            "si2_edge_mean_r_proj_A": float(np.mean(site_r1_edge)) if site_r1_edge else None,
            "si2_edge_sem_r_proj_A": float(np.std(site_r1_edge, ddof=1) / math.sqrt(len(site_r1_edge)))
            if len(site_r1_edge) > 1
            else None,
        },
        "stacked_si3": {
            "n_patches_stacked": stack_info["n_patches_stacked"],
            "shells": stack_info["shells"],
        },
        "patches": {
            "si3": clean_si3,
            "si2_edge": si2_patches,
            "si4": si4_patches,
            "c57": defect_57_patches,
            "bulk_c": bulk_patches,
        },
    }
    (OUT_DIR / "patches.json").write_text(json.dumps(payload, indent=2))
    print(f"\nSaved {OUT_DIR / 'patches.json'}")

    # Plot 3-panel diagnostic figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=160)

    # Panel A: Confirmed Si-C radial distribution out to 3.5 Å (showing true valley ~2.15 Å!)
    ax = axes[0]
    bins = np.linspace(1.0, 3.4, 65)
    ax.hist(sic_dists_all, bins=bins, color="#3b82f6", alpha=0.8, edgecolor="white", linewidth=0.4)
    ax.axvline(1.823, color="#ef4444", ls="--", lw=1.6, label="Old C–C cutoff (1.82 Å)")
    ax.axvline(2.15, color="#10b981", ls="-", lw=1.8, label="True Si–C valley (2.15 Å)")
    ax.axvline(1.60, color="#111827", ls=":", lw=1.4, label="MACE 3-fold proj (1.60 Å)")
    ax.axvline(1.83, color="#f59e0b", ls=":", lw=1.6, label="MACE 2-fold edge (1.83 Å)")
    ax.set_xlabel("Confirmed Si–C projected distance (Å)")
    ax.set_ylabel("Pair count (all 50 frames)")
    ax.set_title("A. Confirmed Si–C Radial Distribution")
    ax.legend(fontsize=8, loc="upper left")

    # Panel B: Stacked 3-fold Si atomic density map
    ax = axes[1]
    pts = np.array(stack_info["stacked_xy_sample"])
    if len(pts):
        ax.scatter(pts[:, 0], pts[:, 1], s=5, alpha=0.22, color="#1e40af", edgecolors="none")
    # Overlay ideal graphene shells
    a = CC_IDEAL
    a1 = np.array([1.5 * a, math.sqrt(3) / 2.0 * a])
    a2 = np.array([1.5 * a, -math.sqrt(3) / 2.0 * a])
    id_pts = []
    for m in range(-3, 4):
        for n in range(-3, 4):
            pA = m * a1 + n * a2
            for pt in (pA, pA + np.array([a, 0.0])):
                if 0.5 < np.linalg.norm(pt) < 4.5:
                    id_pts.append(pt)
    id_pts = np.array(id_pts)
    ax.scatter(id_pts[:, 0], id_pts[:, 1], s=32, facecolors="none", edgecolors="#ef4444", lw=1.3, label="Ideal graphene")
    ax.scatter([0], [0], s=85, color="#f59e0b", edgecolor="black", zorder=5, label="3-fold Si")
    ax.set_xlim(-4.6, 4.6)
    ax.set_ylim(-4.6, 4.6)
    ax.set_aspect("equal")
    ax.set_xlabel("x (Å)")
    ax.set_ylabel("y (Å)")
    ax.set_title(f"B. Stacked 3-fold Si ({stack_info['n_patches_stacked']} patches)")
    ax.legend(fontsize=8, loc="upper right")

    # Panel C: Shell-by-shell radial displacement Δr(r)
    ax = axes[2]
    shs = stack_info["shells"]
    rs = [s["shell_ideal_r_A"] for s in shs]
    drs = [s["radial_disp_dr_A"] for s in shs]
    sems = [s["sem_r_A"] for s in shs]
    ax.axhline(0, color="#6b7280", ls="--", lw=1.0)
    ax.errorbar(rs, drs, yerr=sems, fmt="o-", color="#2563eb", lw=2, capsize=4, markersize=6, label="STEM stacked ± SEM")
    # Mark MACE / PBE predicted 1st-shell projected displacement (+0.176 Å for 1.596 - 1.420)
    ax.scatter([1.42], [1.596 - 1.42], marker="D", s=65, color="#10b981", zorder=5, label="MACE 3-fold (+0.176 Å)")
    ax.scatter([1.42], [1.613 - 1.425], marker="s", s=65, color="#ef4444", zorder=5, label="PBE 3-fold (+0.188 Å)")
    ax.set_xlabel("Ideal graphene shell radius r (Å)")
    ax.set_ylabel("Measured radial displacement Δr (Å)")
    ax.set_title("C. Static Lattice Strain Field Around 3-fold Si")
    ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    out_fig = FIG_DIR / "ladder_step1_patches.png"
    plt.savefig(out_fig, bbox_inches="tight")
    print(f"Saved {out_fig}")


if __name__ == "__main__":
    main()
