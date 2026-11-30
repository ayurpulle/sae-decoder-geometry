"""Apply the rule of notes/prereg_rare_rows_ladder.md to the decoder rows kept by r2_job_rows3.py (CPU, a few minutes).

Per SAE, with the pools, thresholds, numbers of rows and scoring code of r2_rows_summary.py (imported, not changed):
gamma for ALL (latents live on the evaluation split; 8,192 rows and 4,096), FIRING (ALL without the latents that fire
on fewer than 0.01% of 1M tokens) and BODY (FIRING without those that fire on more than 1%), both at 4,096 rows.

Per ladder dataset (embT, embR, randL0): remainder N - R and gap Z - R in each pool, and the three-way verdict of the
first rescoring note for FIRING against ALL (ACCOUNT at half or less in both bulk windows, DO NOT at 80% or more in
both, PARTLY otherwise).
The ladder's rule (r2_ladder_summary.py), on the remainders of each pool: embR against embT and randL0 against trained
layer 0 (results/r2_rows/rows_summary.json): UNINFORMATIVE if the trained remainder is below 0.10 in either bulk
window; ABSENT if the random one is below 0.10 in both; PERSISTS if the random one is at least 0.70 of the trained one
in both; PARTIAL otherwise. The statement that a remainder of this size needs no trained model STANDS if both
comparisons persist with the rare latents left out, STANDS ON ONE if one does, DOES NOT STAND if neither does.
The coupled null at layer 0 (C), by the rule of r2_couple_summary.py with R and N of the first rescoring run, rare
latents left out: per bulk window BRACKETS if C <= R + 0.05, REDUCES if C <= R + 0.5 (N - R), else NO CHANGE; overall
BRACKETS if both bracket, NO CHANGE if either is no change, REDUCES otherwise.
A reading has a verdict only if every SAE it uses reproduces its stored seed-0 standard score within 0.03 in both
bulk windows, has at least 4,096 latents in the pool, and (real SAEs) was trained on data whose weights match the
stored run's by hash.

  python experiments/r2_rows3_summary.py [--dir results/r2_rows3]
Writes <dir>/rows3_summary.json and .txt.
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
import r2_rows_summary as rs  # noqa: E402

LADDER = ["embT", "embR", "randL0"]
LABEL = {"embT": "ladder-embT", "embR": "ladder-embR", "randL0": "ladder-rand_L0", "L0": "gemma-2-2b_L0"}
PAIRS = [("embR", "embT"), ("randL0", "L0")]
REM_MIN, PERSIST = 0.10, 0.70  # r2_ladder_summary.py
BRACKET, HALF = 0.05, 0.5  # r2_couple_summary.py
FIRST = ROOT / "results" / "r2_rows" / "rows_summary.json"
# stored seed-0 standard scores, ranks 31-450 / 101-1000 (results/r2/runs_ladder.jsonl steps real, v0, v1;
# results/r2_cpl/runs_couple.jsonl step K40)
STORED = {("R", "embT"): (0.3138, 0.5757), ("Z", "embT"): (0.8655, 0.9509), ("N", "embT"): (0.6799, 0.8367),
          ("R", "embR"): (0.1926, 0.4573), ("Z", "embR"): (0.8635, 0.9915), ("N", "embR"): (0.6992, 0.8588),
          ("R", "randL0"): (0.4014, 0.7275), ("Z", "randL0"): (1.0209, 1.1796), ("N", "randL0"): (0.9509, 1.1126),
          ("C", "L0"): (0.7857, 0.7854)}
LINES = []


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def which(name):
    """(kind, dataset, rho) of a run name: R real, Z equal-power, N power-matched, C coupled."""
    model = name.split("__")[0]
    kind = "R" if "__real__" in name else "C" if "__Dcpl" in name else "N" if "__D" in name else "Z"
    data = "embT" if "embT" in model else "embR" if "embR" in model else "randL0" if "rand" in model else "L0"
    rho = None if kind == "R" else float(re.search(r"rho([0-9.]+)", name).group(1))
    return kind, data, rho


def sigma_of(out, data, smoke):
    """The saved training Sigma of the dataset (the smoke run's own files first: its labels and sizes differ)."""
    names = [LABEL[data], LABEL[data].replace("ladder-", "ladder-smoke-")]
    dirs = [out / "sigma", ROOT / "results" / "r2" / "sigma"]
    for d in (dirs if smoke else dirs[::-1]):
        for n in names:
            if (d / f"{n}.npz").exists():
                z = np.load(d / f"{n}.npz")
                return z["cov"], rc.slopes(np.sort(np.linalg.eigvalsh(z["cov"]))[::-1]), str(d / f"{n}.npz")
    raise FileNotFoundError(f"no Sigma for {data}")


def bulk(e, pool):
    return e["pools"][pool]["gamma"][2:] if e is not None and pool in e["pools"] else None


def diff(a, b, pool):
    x, y = bulk(a, pool), bulk(b, pool)
    return None if x is None or y is None else [x[i] - y[i] for i in (0, 1)]


def ladder_rule(rr, tr):
    """The verdict of r2_ladder_summary.py for a random dataset's remainder rr against its trained counterpart's tr;
    None when a value is not finite (the toy run's windows can lie beyond its dimension)."""
    if not all(np.isfinite(x) for x in list(rr) + list(tr)):
        return None
    if any(x < REM_MIN for x in tr):
        return "UNINFORMATIVE"
    if all(x < REM_MIN for x in rr):
        return "ABSENT"
    if all(r >= PERSIST * t for r, t in zip(rr, tr)):
        return "PERSISTS"
    return "PARTIAL"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "results" / "r2_rows3"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out = Path(a.dir)
    n_std, n_sub = (256, 128) if a.smoke else (rs.N_STD, rs.N_SUB)
    status = json.loads((out / "rows_status.json").read_text()) if (out / "rows_status.json").exists() else {}
    res = {"n_std": n_std, "n_sub": n_sub, "thresholds": {"rare_below": rs.RARE, "frequent_above": rs.FREQ},
           "saes": {}, "datasets": {}, "ladder": {}, "weights": status.get("weights"),
           "sigma_check": status.get("sigma_check")}
    by = {}
    for f in sorted((out / "wdec").glob("*.npy")):
        name = f.stem
        lat = out / "latents" / f"{name}.npz"
        if not lat.exists() or name.endswith(".tmp"):
            continue
        kind, data, rho = which(name)
        cov, slopes, src = sigma_of(out, data, a.smoke)
        W = np.load(f).astype(np.float64)
        D = (W / np.linalg.norm(W, axis=1, keepdims=True)).astype(np.float32)
        z = np.load(lat)
        le, fr, pi, rq = z["live_eval"].astype(bool), z["freq"], z["pi"], z["rayleigh"]
        rare, freq = le & (fr < rs.RARE), le & (fr > rs.FREQ)
        pools = {"ALL": le, "FIRING": le & ~rare, "BODY": le & ~rare & ~freq, "RARE": rare, "FREQUENT": freq}
        e = {"kind": kind, "data": data, "rho": rho, "n_latents": int(len(D)),
             "sigma": str(Path(src).relative_to(ROOT)) if Path(src).is_relative_to(ROOT) else src,
             "classes": {k: {"n": int(m.sum()), "power": float(pi[m].sum() / max(pi[le].sum(), 1e-300)),
                             "active_per_token": float(fr[m].sum()),
                             "median_rq": float(np.median(rq[m])) if m.any() else None} for k, m in pools.items()},
             "std": rs.gam(D, le, n_std, slopes),
             "pools": {k: rs.gam(D, m, n_sub, slopes) for k, m in pools.items() if m.sum() > 50}}
        if kind != "R":
            U, _ = rs.atoms_of(out, name, cov)
            if U is not None:
                best, _ = rs.match(D, U)
                e["atoms"] = {"n_atoms": int(len(U)), "matched": int((le & (best >= rs.COS)).sum()),
                              "median_cos": {k: float(np.median(best[m])) if m.any() else None for k, m in pools.items()}}
        res["saes"][name] = e
        by[(kind, data)] = e
        del W, D

    first = {}
    if FIRST.exists() and not a.smoke:  # trained layer 0 from the first rescoring run
        for e in json.loads(FIRST.read_text())["saes"].values():
            if e["layer"] == 0 and e["kind"] in ("R", "Z", "N"):
                first[(e["kind"], "L0")] = e
    allk = by | first

    say(f"Pools at n = {n_sub} (ALL also at {n_std}); gamma in ranks 4-50 / 11-150 / 31-450 / 101-1000")
    for (kind, data), e in sorted(allk.items(), key=lambda kv: ((LADDER + ["L0"]).index(kv[0][1]), "RZNC".index(kv[0][0]))):
        c = e["classes"]
        say(f"\n{kind} {data}" + (f" rho {e['rho']:.2f}" if e.get("rho") is not None else "")
            + (" (first rescoring run)" if (kind, data) in first else "")
            + f": ALL {c['ALL']['n']}, rare {c['RARE']['n']} ({c['RARE']['n'] / max(c['ALL']['n'], 1):.1%}), frequent "
              f"{c['FREQUENT']['n']} (power {c['FREQUENT']['power']:.2f}, {c['FREQUENT']['active_per_token']:.1f} per token)")
        g = e["std"]
        say(f"  ALL      n {g['n_used']:>5}: " + " / ".join(f"{x:.3f}" for x in g["gamma"]) + ("  SHORT" if g["short"] else ""))
        for k in ("ALL", "FIRING", "BODY", "RARE", "FREQUENT"):
            if k in e["pools"]:
                g = e["pools"][k]
                say(f"  {k:8s} n {g['n_used']:>5}: " + " / ".join(f"{x:.3f}" for x in g["gamma"])
                    + f"   (pool {g['n_pool']})" + ("  SHORT" if g["short"] else ""))
        if e.get("atoms", {}).get("median_cos"):
            mc = e["atoms"]["median_cos"]
            say("  largest cosine with an atom, median: " + ", ".join(
                f"{k} {mc[k]:.2f}" for k in ("BODY", "RARE", "FREQUENT") if mc.get(k) is not None))

    def usable(kind, data, pool):
        """None when the SAE can enter a verdict for this pool, else the reason it cannot."""
        e = allk.get((kind, data))
        if e is None:
            return f"{kind} of {data} missing"
        if (kind, data) in first:
            return None  # checked by the first run's own rule
        ref, got = STORED.get((kind, data)), e["std"]["gamma"][2:]
        if not a.smoke and ref is not None and not all(abs(g - r) <= rs.REPRO_TOL for g, r in zip(got, ref)):
            return f"{kind} of {data} not reproduced"
        if pool not in e["pools"] or e["pools"][pool]["short"]:
            return f"{kind} of {data}: pool {pool} below {n_sub}"
        if kind == "R" and not a.smoke and (status.get("weights") or {}).get(data, {}).get("match") is not True:
            return f"{data}: weights not confirmed"
        return None

    say("\nRule (notes/prereg_rare_rows_ladder.md)")
    say("Reproduction of the stored seed-0 standard scores (ranks 31-450 / 101-1000):")
    for (kind, data), e in sorted(by.items(), key=lambda kv: ((LADDER + ["L0"]).index(kv[0][1]), "RZNC".index(kv[0][0]))):
        got, ref = e["std"]["gamma"][2:], STORED.get((kind, data))
        ok = None if a.smoke or ref is None else bool(all(abs(g - r) <= rs.REPRO_TOL for g, r in zip(got, ref)))
        e["reproduction"] = {"got": got, "stored": ref, "ok": ok}
        say(f"  {kind} {data}: {got[0]:.3f} / {got[1]:.3f}" + ("" if ref is None else f", stored {ref[0]:.3f} / {ref[1]:.3f}, "
            + ("reproduced" if ok else "NOT REPRODUCED" if ok is False else "not checked")))
    for data, w in (status.get("weights") or {}).items():
        say(f"  {data}: weights {'match' if w.get('match') else 'DIFFER FROM'} the stored run's; covariance differs from "
            f"the saved Sigma by a relative {(status.get('sigma_check') or {}).get(data, {}).get('rel_frobenius_from_saved_sigma', float('nan')):.2e}")

    rem = {}
    for data in LADDER + ["L0"]:
        R, Z, N = allk.get(("R", data)), allk.get(("Z", data)), allk.get(("N", data))
        d = {"verdicts": {}}
        for q, A, kA in (("remainder", N, "N"), ("gap", Z, "Z")):
            vals = {p: diff(A, R, p) for p in ("ALL", "FIRING", "BODY")}
            vals = {p: v for p, v in vals.items() if v is not None}
            if not vals:
                say(f"  {data} {q}: an SAE is missing")
                continue
            d[q] = vals
            say(f"  {data} {q}: " + "; ".join(f"{p} {v[0]:+.3f} / {v[1]:+.3f}" for p, v in vals.items()))
            if data == "L0":
                continue
            for pool in ("FIRING", "BODY"):
                if pool not in vals or "ALL" not in vals:
                    continue
                v, r = rs.verdict(vals[pool], vals["ALL"])
                why = [w for w in (usable("R", data, pool), usable(kA, data, pool)) if w]
                if v is None:
                    why.append("quantity below 0.05 in a window, or not finite")
                state = v if not why else None
                d["verdicts"][f"{q}|{pool}"] = {"verdict": state, "ratio": r, "would_be": v, "why_none": why}
                say(f"    {pool} against ALL: share left " + " / ".join("n/a" if x is None else f"{x:.2f}" for x in r)
                    + f" -> {state or 'NO VERDICT (' + '; '.join(why) + ')'}"
                    + (f" (would be {v})" if state is None and v is not None else ""))
        rem[data] = d.get("remainder", {})
        res["datasets"][data] = d

    say("\nThe ladder's rule on the remainders (random against trained; persists at 0.70 of the trained remainder):")
    persists = {}
    for rand, tr in PAIRS:
        comp = {}
        for pool in ("ALL", "FIRING", "BODY"):
            rr, tt = rem.get(rand, {}).get(pool), rem.get(tr, {}).get(pool)
            if rr is None or tt is None:
                comp[pool] = {"verdict": None, "why_none": ["a remainder is missing"]}
                continue
            v = ladder_rule(rr, tt)
            why = [w for w in (usable("R", rand, pool), usable("N", rand, pool), usable("R", tr, pool),
                               usable("N", tr, pool)) if w] + ([] if v is not None else ["a remainder is not finite"])
            comp[pool] = {"verdict": v if not why else None, "would_be": v, "why_none": why, "random": rr, "trained": tt,
                          "ratio": [r / t if np.isfinite(r) and np.isfinite(t) and t > 0 else None for r, t in zip(rr, tt)]}
            say(f"  {rand} against {tr}, {pool}: {rr[0]:+.3f} / {rr[1]:+.3f} against {tt[0]:+.3f} / {tt[1]:+.3f}, ratio "
                + " / ".join("n/a" if x is None else f"{x:.2f}" for x in comp[pool]["ratio"])
                + f" -> {v if not why else 'NO VERDICT (' + '; '.join(why) + ')' + (', would be ' + v if v else '')}")
        res["ladder"][f"{rand} vs {tr}"] = comp
        persists[rand] = comp.get("FIRING", {}).get("verdict")
    n_p = sum(v == "PERSISTS" for v in persists.values())
    if any(rem.get(tr, {}).get("FIRING") is None for _, tr in PAIRS) or any(rem.get(r, {}).get("FIRING") is None for r, _ in PAIRS):
        reading = "INCOMPLETE (a remainder is missing; rerun with results/r2_rows present)"
    else:
        reading = ["DOES NOT STAND", "STANDS ON ONE (" + ", ".join(k for k, v in persists.items() if v == "PERSISTS") + ")",
                   "STANDS"][n_p]
    res["reading"] = {"comparisons": persists, "statement": reading}
    say(f"Statement that a remainder of this size needs no trained model, rare latents left out: {reading}")

    C, R0, N0 = by.get(("C", "L0")), first.get(("R", "L0")), first.get(("N", "L0"))
    if C is not None:
        cp = {}
        for pool in ("ALL", "FIRING", "BODY"):
            c, r, n = bulk(C, pool), bulk(R0, pool), bulk(N0, pool)
            if c is None or r is None or n is None:
                cp[pool] = {"C": c, "verdict": None, "why_none": ["layer 0 of the first rescoring run is missing"]}
                continue
            if not all(np.isfinite(x) for x in c + r + n):
                cp[pool] = {"C": c, "R": r, "N": n, "verdict": None, "why_none": ["a value is not finite"]}
                continue
            cls = ["BRACKETS" if c[i] <= r[i] + BRACKET else "REDUCES" if c[i] <= r[i] + HALF * (n[i] - r[i])
                   else "NO CHANGE" for i in (0, 1)]
            v = "BRACKETS" if all(x == "BRACKETS" for x in cls) else "NO CHANGE" if "NO CHANGE" in cls else "REDUCES"
            why = [w for w in (usable("C", "L0", pool),) if w]
            cp[pool] = {"C": c, "R": r, "N": n, "per_window": cls, "verdict": v if not why else None, "would_be": v,
                        "why_none": why}
            say(f"  coupled null at layer 0, {pool}: C {c[0]:.3f} / {c[1]:.3f}, R {r[0]:.3f} / {r[1]:.3f}, N {n[0]:.3f} / "
                f"{n[1]:.3f} -> {v if not why else 'NO VERDICT (' + '; '.join(why) + '), would be ' + v}")
        res["coupled"] = cp
    (out / "rows3_summary.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "rows3_summary.txt").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
