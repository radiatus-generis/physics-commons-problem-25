#!/usr/bin/env python3
"""Multi-stage spherical code (Tammes) optimizer: Riesz s-energy -> LogSumExp minimax."""
import argparse
import json
import math
import os
import subprocess
import sys
import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog, minimize
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from provenance_logger import ProvenanceLogger  # noqa: E402

RECORDS = {
    72: 0.906849285445,
    85: 0.922004026342,
    100: 0.933385128903,
    110: 0.939026290863,
    130: 0.948266309315,
    150: 0.955020893900,
    161: 0.958127174616,
    218: 0.968881995145,
    250: 0.972802667761,
    400: 0.982905526758,
}


def fibonacci_lattice(n):
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * idx
    return np.column_stack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])


def fibonacci_sphere(n, rng):
    pts = fibonacci_lattice(n)
    pts += rng.normal(0.0, 0.08, size=pts.shape)
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    return pts


def riesz_obj_grad(flat, n, s):
    X = flat.reshape(n, 3)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    U = X / norms
    G = U @ U.T
    # d2 = 2 * (1 - G)
    d2 = np.maximum(2.0 * (1.0 - G), 1e-15)
    np.fill_diagonal(d2, np.inf)
    inv_pow = d2 ** (-0.5 * s)
    energy = 0.5 * np.sum(inv_pow)
    # d/dU_i sum_{j!=i} (2 - 2 U_i.U_j)^(-s/2) = sum_{j!=i} s * (2 - 2 U_i.U_j)^(-s/2 - 1) * U_j
    weights = s * (d2 ** (-0.5 * s - 1.0))
    np.fill_diagonal(weights, 0.0)
    grad_U = weights @ U
    # Project gradient onto tangent sphere and chain-rule through normalization
    proj = grad_U - np.sum(grad_U * U, axis=1, keepdims=True) * U
    grad_X = proj / norms
    return float(energy), grad_X.ravel()


def lse_obj_grad(flat, n, beta):
    X = flat.reshape(n, 3)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    U = X / norms
    G = U @ U.T
    iu = np.triu_indices(n, k=1)
    dots = G[iu]
    m = np.max(dots)
    ex = np.exp(beta * (dots - m))
    Z = np.sum(ex)
    val = m + math.log(Z) / beta

    W = np.zeros((n, n), dtype=np.float64)
    w_pairs = ex / Z
    W[iu] = w_pairs
    W = W + W.T
    grad_U = W @ U
    proj = grad_U - np.sum(grad_U * U, axis=1, keepdims=True) * U
    grad_X = proj / norms
    return float(val), grad_X.ravel()


def max_cos_float(pts):
    U = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    G = U @ U.T
    np.fill_diagonal(G, -2.0)
    return float(np.max(G))


def run_lse_polish(pts, n, betas, logger, tag, stage_prefix="lse"):
    for beta in betas:
        res = minimize(
            lse_obj_grad, pts.ravel(), args=(n, beta), jac=True,
            method="L-BFGS-B", options={"maxiter": 600, "ftol": 1e-15, "gtol": 1e-12},
        )
        pts = res.x.reshape(n, 3)
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        logger.log_step(f"{stage_prefix}_beta={beta}", tag, {"lse": float(res.fun)}, pts.tolist())
    return pts


def polish_slp(pts, max_iters=30, tol=0.02, r_init=1e-3, r_min=1e-13, logger=None, tag="slp"):
    """Refine spherical code via Sequential Linear Programming (HiGHS) minimax steps."""
    u = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    n = len(u)
    cur_c = max_cos_float(u)
    r = r_init
    iu_i, iu_j = np.triu_indices(n, k=1)
    idx_n = np.arange(n)
    c_obj = np.zeros(3 * n + 1, dtype=np.float64)
    c_obj[-1] = 1.0
    b_eq = np.zeros(n, dtype=np.float64)
    rows_eq = np.repeat(idx_n, 3)
    cols_eq = np.column_stack([3 * idx_n, 3 * idx_n + 1, 3 * idx_n + 2]).ravel()

    for it in range(max_iters):
        g = u @ u.T
        dots = g[iu_i, iu_j]
        mask = dots >= (cur_c - tol)
        act_i = iu_i[mask]
        act_j = iu_j[mask]
        m = len(act_i)

        rows_ub = np.repeat(np.arange(m), 7)
        cols_ub = np.column_stack([
            3 * act_i, 3 * act_i + 1, 3 * act_i + 2,
            3 * act_j, 3 * act_j + 1, 3 * act_j + 2,
            np.full(m, 3 * n, dtype=np.int64),
        ]).ravel()
        vals_ub = np.column_stack([
            u[act_j], u[act_i], np.full(m, -1.0, dtype=np.float64),
        ]).ravel()
        a_ub = sp.csc_matrix((vals_ub, (rows_ub, cols_ub)), shape=(m, 3 * n + 1))
        b_ub = -dots[mask]
        a_eq = sp.csc_matrix((u.ravel(), (rows_eq, cols_eq)), shape=(n, 3 * n + 1))
        bounds = [(-r, r)] * (3 * n) + [(None, None)]

        res = linprog(c_obj, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if res.success:
            delta = res.x[:3 * n].reshape(n, 3)
            cand = u + delta
            cand /= np.linalg.norm(cand, axis=1, keepdims=True)
            cand_c = max_cos_float(cand)
            if cand_c < cur_c:
                u = cand
                cur_c = cand_c
                if logger is not None:
                    logger.log_step("slp_accept", f"{tag}_it{it}", {"max_cos": cur_c, "r": r, "active_pairs": m}, u.tolist())
                continue
            r *= 0.5
            if logger is not None:
                logger.log_step("slp_shrink", f"{tag}_it{it}", {"max_cos": cur_c, "cand_cos": cand_c, "r": r, "active_pairs": m})
        else:
            r *= 0.5
            if logger is not None:
                logger.log_step("slp_fail", f"{tag}_it{it}", {"max_cos": cur_c, "r": r, "status": int(res.status)})

        if r < r_min:
            break

    return u, cur_c


def solve_instance(n, seeds=8, out_dir="submission", from_submission=False, do_polish_slp=False, rattle_trials=0, hole_jump=0):
    rec = RECORDS[n]
    best_c = 2.0
    best_pts = None

    sub_file = os.path.join(out_dir, "tammes.json")
    data = {}
    if os.path.exists(sub_file):
        try:
            with open(sub_file) as f:
                data = json.load(f)
        except Exception:
            data = {}

    existing_c = 2.0
    existing_pts = None
    if str(n) in data:
        existing_pts = np.array(data[str(n)], dtype=np.float64)
        existing_pts /= np.linalg.norm(existing_pts, axis=1, keepdims=True)
        existing_c = max_cos_float(existing_pts)

    if from_submission:
        if existing_pts is None:
            raise ValueError(f"No saved configuration for N={n} in {sub_file}")
        seed_list = [1000 * n + 50000 + t for t in range(rattle_trials)]
        warm_start_origin = f"Loaded saved configuration for N={n} from {sub_file}"
        permitted_inputs = ["numpy", "scipy.optimize.minimize (L-BFGS-B)", f"existing {sub_file} for N={n}"]
    else:
        seed_list = [1000 * n + s for s in range(seeds)] + [1000 * n + 50000 + t for t in range(rattle_trials)]
        warm_start_origin = "Purely synthetic random points on S^2 (no external spherical code tables)"
        permitted_inputs = ["numpy", "scipy.optimize.minimize (L-BFGS-B)", "synthetic Fibonacci-lattice + Gaussian jitter init"]

    if do_polish_slp or rattle_trials > 0 or hole_jump > 0:
        permitted_inputs.append("scipy.optimize.linprog (HiGHS)")

    logger = ProvenanceLogger(
        problem_id="p25",
        out_dir=".",
        seeds=seed_list,
        warm_start_origin=warm_start_origin,
        permitted_inputs=permitted_inputs,
    )

    if from_submission:
        best_pts = existing_pts.copy()
        best_c = existing_c
        diff = best_c - rec
        print(f"[N={n} loaded] max_cos={best_c:.15f} vs rec={rec:.12f} (diff={diff:+.3e})", flush=True)
        logger.log_step("load_submission", f"n{n}", {"max_cos": best_c, "diff_vs_rec": diff}, best_pts.tolist())
    else:
        for seed in range(seeds):
            rng = np.random.default_rng(1000 * n + seed)
            pts = fibonacci_sphere(n, rng)
            for s in (2.0, 8.0, 32.0):
                res = minimize(riesz_obj_grad, pts.ravel(), args=(n, s), jac=True, method="L-BFGS-B", options={"maxiter": 400})
                pts = res.x.reshape(n, 3)
                pts /= np.linalg.norm(pts, axis=1, keepdims=True)
                logger.log_step(f"riesz_s={s}", f"n{n}_seed{seed}", {"energy": float(res.fun)}, pts.tolist())

            pts = run_lse_polish(pts, n, (100.0, 800.0, 5000.0, 30000.0, 150000.0), logger, f"n{n}_seed{seed}")

            c = max_cos_float(pts)
            diff = c - rec
            print(f"[N={n} seed={seed:02d}] max_cos={c:.15f} vs rec={rec:.12f} (diff={diff:+.3e})", flush=True)
            if c < best_c:
                best_c = c
                best_pts = pts.copy()
                logger.log_step("best_improvement", f"n{n}_seed{seed}", {"max_cos": c, "diff_vs_rec": diff}, best_pts.tolist())

    if do_polish_slp and best_pts is not None:
        pts_slp, c_slp = polish_slp(best_pts, logger=logger, tag=f"n{n}_slp")
        diff = c_slp - rec
        print(f"[N={n} slp] max_cos={c_slp:.15f} vs rec={rec:.12f} (diff={diff:+.3e})", flush=True)
        if c_slp < best_c:
            best_c = c_slp
            best_pts = pts_slp.copy()
            logger.log_step("slp_improvement", f"n{n}_slp", {"max_cos": best_c, "diff_vs_rec": diff}, best_pts.tolist())

    if rattle_trials > 0 and best_pts is not None:
        scales = [0.015, 0.03, 0.05]
        for trial in range(rattle_trials):
            scale = scales[trial % len(scales)]
            rng = np.random.default_rng(1000 * n + 50000 + trial)
            noise = rng.normal(0.0, scale, size=best_pts.shape)
            tang = noise - np.sum(noise * best_pts, axis=1, keepdims=True) * best_pts
            pts = best_pts + tang
            pts /= np.linalg.norm(pts, axis=1, keepdims=True)
            logger.log_step("rattle_perturb", f"n{n}_trial{trial}", {"scale": scale, "start_max_cos": best_c}, pts.tolist())

            pts = run_lse_polish(pts, n, (500.0, 2000.0, 8000.0), logger, f"n{n}_trial{trial}", stage_prefix="rattle_lse")
            pts, c_trial = polish_slp(pts, logger=logger, tag=f"n{n}_trial{trial}_slp")
            diff = c_trial - rec
            print(f"[N={n} rattle={trial:02d} scale={scale}] max_cos={c_trial:.15f} vs rec={rec:.12f} (diff={diff:+.3e})", flush=True)
            if c_trial < best_c:
                best_c = c_trial
                best_pts = pts.copy()
                logger.log_step("rattle_improvement", f"n{n}_trial{trial}", {"max_cos": best_c, "diff_vs_rec": diff, "scale": scale}, best_pts.tolist())

    if hole_jump > 0 and best_pts is not None:
        cands = fibonacci_lattice(2500)
        for k in range(hole_jump):
            U = best_pts.copy()
            G = U @ U.T
            np.fill_diagonal(G, -2.0)
            point_max_dots = np.max(G, axis=1)
            slack_indices = np.argsort(point_max_dots)[:10]
            slack_idx = int(slack_indices[k % len(slack_indices)])

            remaining = np.delete(U, slack_idx, axis=0)
            cand_max_dots = np.max(cands @ remaining.T, axis=1)
            hole_indices = np.argsort(cand_max_dots)[:8]
            hole_idx = int(hole_indices[k % len(hole_indices)])

            pts = U.copy()
            pts[slack_idx] = cands[hole_idx]
            pts /= np.linalg.norm(pts, axis=1, keepdims=True)
            logger.log_step(
                "hole_jump_teleport",
                f"n{n}_hj{k}",
                {
                    "slack_idx": slack_idx,
                    "slack_max_cos": float(point_max_dots[slack_idx]),
                    "hole_idx": hole_idx,
                    "hole_max_cos": float(cand_max_dots[hole_idx]),
                    "start_max_cos": best_c,
                },
                pts.tolist(),
            )

            res = minimize(
                riesz_obj_grad, pts.ravel(), args=(n, 4.0), jac=True,
                method="L-BFGS-B", options={"maxiter": 150},
            )
            pts = res.x.reshape(n, 3)
            pts /= np.linalg.norm(pts, axis=1, keepdims=True)
            logger.log_step("hole_jump_riesz_s=4.0", f"n{n}_hj{k}", {"energy": float(res.fun)}, pts.tolist())

            pts = run_lse_polish(pts, n, (200.0, 1000.0, 5000.0), logger, f"n{n}_hj{k}", stage_prefix="hole_jump_lse")
            pts, c_trial = polish_slp(pts, logger=logger, tag=f"n{n}_hj{k}_slp")
            diff = c_trial - rec
            print(f"[N={n} hole_jump={k:02d} slack={slack_idx} hole={hole_idx}] max_cos={c_trial:.15f} vs rec={rec:.12f} (diff={diff:+.3e})", flush=True)
            if c_trial < best_c:
                best_c = c_trial
                best_pts = pts.copy()
                logger.log_step(
                    "hole_jump_improvement",
                    f"n{n}_hj{k}",
                    {"max_cos": best_c, "diff_vs_rec": diff, "slack_idx": slack_idx, "hole_idx": hole_idx},
                    best_pts.tolist(),
                )

    os.makedirs(out_dir, exist_ok=True)
    if best_pts is not None and best_c < existing_c:
        data[str(n)] = [[float(f"{v:.17g}") for v in row] for row in best_pts]
        with open(sub_file, "w") as f:
            json.dump(data, f)
        logger.log_step("save_submission", f"n{n}", {"max_cos": best_c, "prev_max_cos": existing_c}, best_pts.tolist())
    else:
        logger.log_step("skip_save_submission", f"n{n}", {"best_max_cos": best_c, "existing_max_cos": existing_c})

    logger.finalize([sub_file] if os.path.exists(sub_file) else [], summary_note=f"N={n} best max_cos={best_c:.15f} vs rec={rec:.12f}")

    subprocess.run([sys.executable, "task_pkg/tasks/tammes-spherical-codes/tests/check.py", out_dir])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=72, choices=sorted(RECORDS))
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--from-submission", action="store_true",
                    help="Load saved points for --n from submission/tammes.json as starting configuration")
    ap.add_argument("--polish-slp", action="store_true",
                    help="Run 30 iterations of Sequential Linear Programming minimax refinement")
    ap.add_argument("--rattle-trials", type=int, default=0,
                    help="Run K basin-hopping rattle trials from the best configuration")
    ap.add_argument("--hole-jump", type=int, default=0,
                    help="Run K hole-jump trials from the best configuration")
    args = ap.parse_args()
    solve_instance(
        args.n,
        seeds=args.seeds,
        from_submission=args.from_submission,
        do_polish_slp=args.polish_slp,
        rattle_trials=args.rattle_trials,
        hole_jump=args.hole_jump,
    )
