"""CPU pre-check for a coupled power-matched null, and two checks on the equal-power null. No SAE is trained.

Run:  python experiments/coupling_precheck.py [--exact]        (CPU; a few minutes, about half an hour with --exact)
Writes results/r2/pilot_power/coupling_precheck.json.

Background. For a dictionary A (M x d) with A^T A = Sigma and atom powers p_j = ||a_j||^2, the second moment of the
unit directions u_j = a_j / sqrt(p_j) is sum_j a_j a_j^T / p_j: Sigma with each atom's contribution divided by its
power. With equal powers it is Sigma / p exactly. How far a covariance-exact dictionary's direction cloud departs from
Sigma therefore depends only on how power is tied to direction.

Part A (equal-power null and the isotropic floor)
  A1  gamma of an isotropic cloud of 8,192 unit vectors against each dataset's Sigma (4 draws), beside the real SAE's.
  A2  the equal-power dictionary A = R Sigma^{1/2}: spread of its atom powers, and the same construction iterated to
      exactly equal powers (r2_pmatch_gen.build with equal targets), whose direction cloud must have gamma = 1.

Part B (a family of power-matched dictionaries that differ only in the coupling of power to direction)
  Targets: the capped power quantiles of the real seed-0 SAE, exactly as the power-matched null V1 uses them.
  Placement: atoms sorted by power; atom j is centred at the eigen-index where Sigma's cumulative eigenvalue share
  equals the cumulative power share at the atom's midpoint (strongest atoms on the leading eigenvectors, in order).
  Its squared coordinates in Sigma's eigenbasis are lam_k * exp(-(log10 rank_k - log10 rank_centre)^2 / (2 w^2)) times
  chi-square noise, so w (decades of rank) sets how tightly power is tied to direction. w = inf is V1's start
  (Sigma^{1/2} z, power independent of direction).
  Each start is scored as it is; with --exact the listed (dataset, w) pairs are also run through V1's alternating
  iteration (optimal-transport correction to A^T A = Sigma, then rescaling to the target powers) and scored again.
  Reported per dictionary: gamma of the atom cloud in the four windows (all 8,192 unit rows, centred, as dictionaries
  are scored elsewhere), log10 Rayleigh-quotient quantiles, Spearman(power, quotient), and the share of 1,000 sampled
  atoms with another atom at |cos| > 0.5.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import r2_common as rc  # noqa: E402
import r2_pmatch_gen as pg  # noqa: E402
from train_sae import sparse_dictionary  # noqa: E402

R2 = ROOT / "results/r2"
M = 8192
WIDTHS = [0.05, 0.1, 0.2, 0.4, 0.8, float("inf")]
DATASETS = {  # name: (sigma file, run prefix of the real SAEs, rows file)
    "gemmaL13": ("gemma-2-2b_L13.npz", "gemma-2-2b__blocks.13.hook_resid_post", "runs_real.jsonl"),
    "gemmaL0": ("gemma-2-2b_L0.npz", "gemma-2-2b__blocks.0.hook_resid_post", "runs_real.jsonl"),
    "embT": ("ladder-embT.npz", "ladder-embT__blocks.0.hook_resid_post", "runs_ladder.jsonl"),
    "embR": ("ladder-embR.npz", "ladder-embR__blocks.0.hook_resid_post", "runs_ladder.jsonl"),
    "randL0": ("ladder-rand_L0.npz", "ladder-rand__blocks.0.hook_resid_post", "runs_ladder.jsonl"),
}
EXACT = [("gemmaL13", 0.1), ("gemmaL13", 0.4), ("gemmaL13", 0.8), ("gemmaL13", float("inf")),  # inf reproduces V1's atoms
         ("gemmaL0", 0.1), ("gemmaL0", 0.4), ("gemmaL0", 0.8), ("embR", 0.1), ("embR", 0.4)]
W = [str(w) for w in rc.WINDOWS]


def load_sigma(name):
    z = np.load(R2 / "sigma" / name)
    lam, U = np.linalg.eigh(z["cov"].astype(np.float64))
    o = np.argsort(lam)[::-1]
    lam = np.clip(lam[o], lam.max() * 1e-10, None)
    return z["cov"].astype(np.float64), lam, U[:, o], rc.slopes(lam)


def cloud_gamma(Wu, sig_slopes):
    """gamma of the centred cloud of unit rows Wu, all rows (rotation-invariant, so eigenbasis coordinates are fine)."""
    e = rc._eigvals(np.asarray(Wu, np.float32), center=True)[0]
    s = rc.slopes(e)
    return {w: float(s[w] / sig_slopes[w]) for w in W}


def real_gamma(prefix, rows_file):
    rows = [json.loads(l) for l in open(R2 / rows_file)]
    g = [r["gamma_fixed"] for r in rows if "gamma_fixed" in r and r["run"].startswith(prefix + "__real__w16384__k40__s")
         and not r.get("whitened")]
    return {w: float(np.mean([x[w] for x in g])) for w in W}, len(g)


def atom_stats(A, lam, sig_slopes, seed=0):
    p = (A ** 2).sum(1)
    U_ = A / np.sqrt(p)[:, None]
    rq = (U_ ** 2 * lam).sum(1) / lam.mean()
    idx = np.random.default_rng(seed).choice(len(A), 1000, replace=False)
    c = np.abs(U_[idx] @ U_.T)
    c[np.arange(len(idx)), idx] = 0
    return {"gamma": cloud_gamma(U_, sig_slopes),
            "rq_log10_quantiles": {str(q): float(np.quantile(np.log10(rq), q)) for q in (.01, .1, .5, .9, .99)},
            "rq_mean": float(rq.mean()), "spearman_power_rq": pg.spearman(p, rq),
            "share_with_neighbour_cos_above_0.5": float((c.max(1) > 0.5).mean()),
            "power_top1pct": pg.lorenz(p)["share_top1pct"]}


def coupled_start(lam, p_desc, w, seed):
    """Rows sqrt(p_j) u_j in Sigma's eigenbasis; u_j centred at the comonotone eigen-index with width w decades."""
    d = len(lam)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((len(p_desc), d))
    if np.isinf(w):
        q = np.broadcast_to(lam, z.shape)
    else:
        E = np.cumsum(lam) / lam.sum()
        P = np.cumsum(p_desc) / p_desc.sum()
        mid = P - p_desc / p_desc.sum() / 2
        centre = np.minimum(np.searchsorted(E, mid), d - 1)
        lr = np.log10(np.arange(1, d + 1))
        q = lam[None, :] * np.exp(-0.5 * ((lr[None, :] - lr[centre][:, None]) / w) ** 2)
    u = np.sqrt(q) * z
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    return u * np.sqrt(p_desc)[:, None]


def make_exact(At_np, lam_np, p_target, max_iter=200, tol=0.01, log=print):
    """V1's loop from a given start: OT correction to A^T A = diag(lam), targets re-assigned by power rank, rescale."""
    lam = torch.tensor(lam_np, dtype=torch.float64)
    At = torch.tensor(At_np, dtype=torch.float64)
    t_sorted = torch.sort(torch.tensor(np.ascontiguousarray(p_target), dtype=torch.float64), descending=True).values
    t0 = time.time()
    for it in range(max_iter):
        A = pg._ot_correct(At, lam)
        p = A.pow(2).sum(1)
        pt = torch.empty_like(p)
        pt[torch.argsort(p, descending=True)] = t_sorted
        perr = float((p / pt).log().abs().max())
        if perr < tol:
            break
        At = A * (pt / p).sqrt()[:, None]
    A = A.numpy()
    err = float(np.linalg.norm(A.T @ A - np.diag(lam_np)) / np.linalg.norm(lam_np))
    log(f"    exact: {it + 1} rounds, power err {perr:.1e}, cov err {err:.1e}, {time.time() - t0:.0f}s")
    return A, {"iterations": it + 1, "power_max_abs_log_err": perr, "cov_rel_frob_err": err, "converged": perr < tol}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact", action="store_true")
    args = ap.parse_args()
    out_path = R2 / "pilot_power" / "coupling_precheck.json"
    out = json.load(open(out_path)) if out_path.exists() else {}
    out.setdefault("A", {})
    out.setdefault("B", {})

    for name, (sg, prefix, rows_file) in DATASETS.items():
        cov, lam, U, ss = load_sigma(sg)
        d = len(lam)
        rg, n_real = real_gamma(prefix, rows_file)
        print(f"== {name}: Sigma slopes {[round(ss[w], 3) for w in W]}, real gamma ({n_real} seeds) {[round(rg[w], 3) for w in W]}")

        # A1 isotropic floor
        rng = np.random.default_rng(12345)
        iso = []
        for _ in range(4):
            Z = rng.standard_normal((M, d))
            iso.append(cloud_gamma(Z / np.linalg.norm(Z, axis=1, keepdims=True), ss))
        iso_m = {w: float(np.mean([x[w] for x in iso])) for w in W}
        iso_sd = {w: float(np.std([x[w] for x in iso])) for w in W}
        print(f"   isotropic floor {[round(iso_m[w], 3) for w in W]} (sd <= {max(iso_sd.values()):.3f})")
        a = {"sigma_slope": ss, "real_gamma_fixed": rg, "real_n_seeds": n_real, "isotropic_gamma": iso_m, "isotropic_gamma_sd": iso_sd}

        # A2 equal-power dictionary
        A0 = sparse_dictionary(cov, M, 0).astype(np.float64) @ U  # eigenbasis coordinates
        p0 = (A0 ** 2).sum(1)
        a["equal_power_dictionary"] = {"power_cv": float(p0.std() / p0.mean()), "power_p99_over_p1": float(np.quantile(p0, .99) / np.quantile(p0, .01)),
                                       "power_max_over_min": float(p0.max() / p0.min()), **atom_stats(A0, lam, ss)}
        e0 = a["equal_power_dictionary"]
        print(f"   R Sigma^1/2 atoms: power cv {e0['power_cv']:.3f}, p99/p1 {e0['power_p99_over_p1']:.2f}, gamma {[round(e0['gamma'][w], 3) for w in W]}")
        if name in ("gemmaL13", "embR") and args.exact:
            Aeq, info = make_exact(A0, lam, np.full(M, lam.sum() / M), tol=1e-6)
            a["exactly_equal_power_dictionary"] = {**info, **atom_stats(Aeq, lam, ss)}
            print(f"   exactly equal powers: gamma {[round(a['exactly_equal_power_dictionary']['gamma'][w], 4) for w in W]}")
        out["A"][name] = {**out["A"].get(name, {}), **a}

        # B coupled power-matched dictionaries
        z = np.load(R2 / "power" / f"{prefix}__real__w16384__k40__s0.npz")
        live = z["live"].astype(bool)
        pi, rq_real = z["pi"][live], z["rayleigh"][live]
        p_share, _ = pg.targets(pi, rq_real, M)
        p_t, moved = pg.project_majorized(p_share, lam, margin=0.9)
        p_desc = np.sort(p_t)[::-1].copy()
        b = out["B"].setdefault(name, {})
        b["real_latents"] = {"rq_log10_quantiles": {str(q): float(np.quantile(np.log10(rq_real), q)) for q in (.01, .1, .5, .9, .99)},
                             "rq_mean": float(rq_real.mean()), "spearman_power_rq": pg.spearman(pi, rq_real),
                             "power_top1pct": pg.lorenz(pi)["share_top1pct"], "n_live": int(live.sum())}
        b["power_share_moved_by_cap"] = moved
        print(f"   real latents: log10 rq quantiles {[round(v, 2) for v in b['real_latents']['rq_log10_quantiles'].values()]}, "
              f"spearman {b['real_latents']['spearman_power_rq']:.2f}")
        for w in WIDTHS:
            key = f"w={w}"
            At = coupled_start(lam, p_desc, w, seed=777)
            S = At.T @ At
            st = {"start": {**atom_stats(At, lam, ss), "cov_rel_frob_err": float(np.linalg.norm(S - np.diag(lam)) / np.linalg.norm(lam))}}
            s = st["start"]
            print(f"   w={w:<5} start: gamma {[round(s['gamma'][x], 3) for x in W]}  rq q50 {s['rq_log10_quantiles']['0.5']:.2f}  "
                  f"spearman {s['spearman_power_rq']:.2f}  near-dup {s['share_with_neighbour_cos_above_0.5']:.2f}  cov err {s['cov_rel_frob_err']:.2f}")
            if args.exact and (name, w) in EXACT:
                A, info = make_exact(At, lam, p_desc)
                cosm = float(np.mean(np.abs((A * At).sum(1)) / np.linalg.norm(A, axis=1) / np.linalg.norm(At, axis=1)))
                st["exact"] = {**info, **atom_stats(A, lam, ss), "mean_abs_cos_to_start": cosm}
                e = st["exact"]
                print(f"   w={w:<5} exact: gamma {[round(e['gamma'][x], 3) for x in W]}  rq q50 {e['rq_log10_quantiles']['0.5']:.2f}  "
                      f"spearman {e['spearman_power_rq']:.2f}  near-dup {e['share_with_neighbour_cos_above_0.5']:.2f}  cos to start {cosm:.3f}")
            b[key] = {**b.get(key, {}), **st}
        json.dump(out, open(out_path, "w"), indent=1)
    print("wrote", out_path)


if __name__ == "__main__":
    main()
