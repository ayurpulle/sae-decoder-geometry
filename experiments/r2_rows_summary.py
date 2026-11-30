"""Apply the rule of notes/prereg_rare_rows.md to the decoder rows kept by r2_job_rows.py (CPU, a few minutes).

For every SAE in <dir>/wdec with its per-latent arrays in <dir>/latents: gamma in the four windows, by the paper's
scoring code (r2_common._cloud_stats), for the pools
  ALL      latents live on the evaluation split (the paper's pool), at n = 8,192 and at n = 4,096
  FIRING   ALL without the latents that fire on fewer than 0.01% of the 1M-token sample, at n = 4,096
  BODY     FIRING without the latents that fire on more than 1% of tokens, at n = 4,096
  RARE, FREQUENT   those two classes alone (descriptive; on all of their latents when fewer than 4,096)
and, for the nulls, each latent's largest cosine with a dictionary atom (matched at 0.9 or more).
Then per layer: gap = Z - R and remainder = N - R in each pool, and the verdicts of the note.

  python experiments/r2_rows_summary.py [--dir results/r2_rows]
Writes <dir>/rows_summary.json and prints the summary (also to <dir>/rows_summary.txt).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import r2_common as rc  # noqa: E402

WIN = [str(w) for w in rc.WINDOWS]
BULK = WIN[2:]
RARE, FREQ, COS = 1e-4, 1e-2, 0.9
N_STD, N_SUB = 8192, 4096
REPRO_TOL, MIN_REM = 0.03, 0.05
# stored seed-0 values, ranks 31-450 / 101-1000 (runs_real.jsonl step Q1, runs_sparse2.jsonl, runs_pmatch.jsonl)
STORED = {("R", 13): (0.5951, 0.8656), ("R", 0): (0.3755, 0.6245), ("Z", 13): (0.9300, 1.1561),
          ("Z", 0): (0.9061, 1.0304), ("N", 13): (0.7507, 0.9937), ("N", 0): (0.7340, 0.9155)}
LINES = []


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def sigma_of(out, layer, label_hint):
    for p in ([out / "sigma" / f"{label_hint}.npz"] if label_hint else []) + [
            ROOT / "results" / "r2" / "sigma" / f"gemma-2-2b_L{layer}.npz", out / "sigma" / f"gemma-2-2b_L{layer}.npz"]:
        if p.exists():
            z = np.load(p)
            return z["cov"], rc.slopes(np.sort(np.linalg.eigvalsh(z["cov"]))[::-1]), str(p)
    raise FileNotFoundError(f"no Sigma for layer {layer}")


def kind_of(name):
    layer = int(re.search(r"blocks\.(\d+)\.", name).group(1))
    if "__real__" in name:
        return "R", layer, None
    rho = float(re.search(r"rho([0-9.]+)", name).group(1))
    if "__D" in name:
        return "N", layer, rho
    return ("Z" if rho > 0 else "Z0"), layer, rho


def gam(D, mask, n_fix, slopes):
    cs = rc._cloud_stats(D, mask, 40, 0, n_fix, slopes)
    return {"n_pool": int(mask.sum()), "n_used": cs["n_fix_used"], "short": bool(cs["fixed_n_short"]),
            "gamma": [float(cs["gamma_fixed"][w]) for w in WIN], "sd": [float(cs["gamma_fixed_sd"][w]) for w in WIN]}


def atoms_of(out, name, cov):
    """Unit atoms of the dictionary this null was trained on, and their powers."""
    M = int(re.search(r"__M(\d+)__", name).group(1))
    m = re.search(r"__D(\w+)$", name)
    if m:
        p = out / "dicts" / f"{m.group(1)}.npz"
        if not p.exists():
            return None, None
        A = np.load(p)["A"].astype(np.float64)
    else:
        from train_sae import sparse_dictionary
        A = sparse_dictionary(cov, M, 0).astype(np.float64)
    pw = (A ** 2).sum(1)
    return (A / np.sqrt(pw)[:, None]).astype(np.float32), pw


def match(D, U):
    best, arg = np.empty(len(D), np.float32), np.empty(len(D), np.int64)
    for i in range(0, len(D), 2048):
        c = D[i:i + 2048] @ U.T
        arg[i:i + 2048] = c.argmax(1)
        best[i:i + 2048] = c.max(1)
    return best, arg


def verdict(part, whole):
    """ACCOUNT / DO NOT / PARTLY for one quantity in the two bulk windows; None where the rule gives no verdict."""
    if not all(np.isfinite(x) for x in list(part) + list(whole)):
        return None, [None, None]
    if any(w < MIN_REM for w in whole):
        return None, [None if w < MIN_REM else p / w for p, w in zip(part, whole)]
    r = [p / w for p, w in zip(part, whole)]
    if all(x <= 0.5 for x in r):
        return "ACCOUNT", r
    if all(x >= 0.8 for x in r):
        return "DO NOT", r
    return "PARTLY", r


def main():
    global N_STD, N_SUB
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "results" / "r2_rows"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out = Path(a.dir)
    if a.smoke:
        N_STD, N_SUB = 256, 128
    res = {"n_std": N_STD, "n_sub": N_SUB, "thresholds": {"rare_below": RARE, "frequent_above": FREQ, "cos": COS},
           "saes": {}, "layers": {}}
    by = {}
    for f in sorted((out / "wdec").glob("*.npy")):
        name = f.stem
        lat = out / "latents" / f"{name}.npz"
        if not lat.exists() or name.endswith(".tmp"):
            continue
        kind, layer, rho = kind_of(name)
        hint = None
        if a.smoke:  # the smoke run's Sigma files carry its own labels
            hint = f"robust-smoke-p_L{layer}" if kind == "R" else f"gemma-2-2b_L{layer}"
            if kind == "R" and (out / "real" / "sigma" / f"{hint}.npz").exists():
                z = np.load(out / "real" / "sigma" / f"{hint}.npz")
                cov, slopes, src = z["cov"], rc.slopes(np.sort(np.linalg.eigvalsh(z["cov"]))[::-1]), "real/sigma"
            else:
                cov, slopes, src = sigma_of(out, layer, hint)
        else:
            cov, slopes, src = sigma_of(out, layer, hint)
        W = np.load(f).astype(np.float64)
        D = (W / np.linalg.norm(W, axis=1, keepdims=True)).astype(np.float32)
        z = np.load(lat)
        le, fr, pi, rq = z["live_eval"].astype(bool), z["freq"], z["pi"], z["rayleigh"]
        rare, freq = le & (fr < RARE), le & (fr > FREQ)
        pools = {"ALL": le, "FIRING": le & ~rare, "BODY": le & ~rare & ~freq, "RARE": rare, "FREQUENT": freq}
        e = {"kind": kind, "layer": layer, "rho": rho, "sigma": src, "n_latents": int(len(D)),
             "classes": {k: {"n": int(m.sum()), "power": float(pi[m].sum() / max(pi[le].sum(), 1e-300)),
                             "active_per_token": float(fr[m].sum()),
                             "median_rq": float(np.median(rq[m])) if m.any() else None} for k, m in pools.items()},
             "std": gam(D, le, N_STD, slopes), "pools": {k: gam(D, m, N_SUB, slopes) for k, m in pools.items() if m.sum() > 50}}
        if kind != "R":
            U, apow = atoms_of(out, name, cov)
            if U is not None:
                best, arg = match(D, U)
                mt = le & (best >= COS)
                e["atoms"] = {"n_atoms": int(len(U)), "matched": int(mt.sum()), "distinct_atoms": int(len(np.unique(arg[mt]))),
                              "matched_by_class": {k: int((m & mt).sum()) for k, m in pools.items()},
                              "power_share_of_matched_atoms": float(apow[np.unique(arg[mt])].sum() / apow.sum()),
                              "median_cos": {k: float(np.median(best[m])) if m.any() else None for k, m in pools.items()},
                              "share_of_between_matched": float((pools["BODY"] & mt).sum() / max(pools["BODY"].sum(), 1))}
                if mt.sum() > 50:
                    e["pools"]["MATCHED"] = gam(D, mt, N_SUB, slopes)
        res["saes"][name] = e
        by[(kind, layer)] = e
        del W, D

    say(f"Pools at n = {N_SUB} (ALL also at {N_STD}); gamma in ranks 4-50 / 11-150 / 31-450 / 101-1000")
    for (kind, layer), e in sorted(by.items(), key=lambda kv: (-kv[0][1], kv[0][0])):
        c = e["classes"]
        say(f"\n{kind} layer {layer}" + (f" rho {e['rho']:.2f}" if e["rho"] is not None else "")
            + f": ALL {c['ALL']['n']}, rare {c['RARE']['n']} ({c['RARE']['n'] / max(c['ALL']['n'], 1):.1%}), frequent "
              f"{c['FREQUENT']['n']} (power {c['FREQUENT']['power']:.2f}, {c['FREQUENT']['active_per_token']:.1f} per token)")
        g = e["std"]
        say(f"  ALL      n {g['n_used']:>5}: " + " / ".join(f"{x:.3f}" for x in g["gamma"]) + ("  SHORT" if g["short"] else ""))
        for k in ("ALL", "FIRING", "BODY", "MATCHED", "RARE", "FREQUENT"):
            if k in e["pools"]:
                g = e["pools"][k]
                say(f"  {k:8s} n {g['n_used']:>5}: " + " / ".join(f"{x:.3f}" for x in g["gamma"])
                    + f"   (pool {g['n_pool']})" + ("  SHORT" if g["short"] else ""))
        if "atoms" in e:
            t = e["atoms"]
            say(f"  atoms: {t['matched']} latents matched at cos >= {COS} to {t['distinct_atoms']} of {t['n_atoms']} atoms "
                f"({t['power_share_of_matched_atoms']:.1%} of the dictionary's power); by class "
                + ", ".join(f"{k} {v}" for k, v in t["matched_by_class"].items() if k != "ALL")
                + f"; {t['share_of_between_matched']:.1%} of the latents in between")

    say("\nRule (notes/prereg_rare_rows.md)")
    for layer in sorted({L for _, L in by}, reverse=True):
        R, Z, N = by.get(("R", layer)), by.get(("Z", layer)), by.get(("N", layer))
        lay = {"reproduction": {}, "verdicts": {}}
        for kind, e in (("R", R), ("Z", Z), ("N", N)):
            if e is None:
                lay["reproduction"][kind] = None
                continue
            got = e["std"]["gamma"][2:]
            ref = STORED.get((kind, layer))
            ok = None if a.smoke or ref is None else bool(all(abs(g - r) <= REPRO_TOL for g, r in zip(got, ref)))
            lay["reproduction"][kind] = {"got": got, "stored": ref, "ok": ok, "short": e["std"]["short"]}
            say(f"  layer {layer} {kind}: standard score {got[0]:.3f} / {got[1]:.3f}"
                + ("" if ref is None else f", stored {ref[0]:.3f} / {ref[1]:.3f}, " + ("reproduced" if ok else "NOT REPRODUCED" if ok is False else "not checked")))
        for q, A, B in (("remainder", N, R), ("gap", Z, R)):
            if A is None or B is None:
                say(f"  layer {layer} {q}: no verdict (an SAE is missing)")
                continue
            vals = {}
            for pool in ("ALL", "FIRING", "BODY"):
                if pool in A["pools"] and pool in B["pools"]:
                    vals[pool] = [A["pools"][pool]["gamma"][i] - B["pools"][pool]["gamma"][i] for i in (2, 3)]
            lay[q] = vals
            say(f"  layer {layer} {q}: " + "; ".join(f"{p} {v[0]:+.3f} / {v[1]:+.3f}" for p, v in vals.items()))
            repro = all((lay["reproduction"].get(k) or {}).get("ok") is not False for k in ("R", "N" if q == "remainder" else "Z"))
            for pool in ("FIRING", "BODY"):
                if pool not in vals or "ALL" not in vals:
                    continue
                big = all(not x["pools"][pool]["short"] for x in (A, B))
                v, r = verdict(vals[pool], vals["ALL"])
                state = v if (repro and big and v is not None) else None
                why = [] if state else ([] if repro else ["not reproduced"]) + ([] if big else ["pool below n"]) + (
                    [] if v is not None else ["quantity below 0.05 in a window, or not finite"])
                lay["verdicts"][f"{q}|{pool}"] = {"verdict": state, "ratio": r, "would_be": v, "why_none": why}
                say(f"    {pool} against ALL: ratio " + " / ".join("n/a" if x is None else f"{x:.2f}" for x in r)
                    + f" -> {state or 'NO VERDICT (' + ', '.join(why) + ')'}"
                    + (f" (would be {v})" if state is None and v is not None else ""))
        res["layers"][str(layer)] = lay
    (out / "rows_summary.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "rows_summary.txt").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
