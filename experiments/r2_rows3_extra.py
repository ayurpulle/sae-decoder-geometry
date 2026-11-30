"""Checks on the ladder rescoring that were chosen after its result was seen (descriptive; the rule is applied by
r2_rows3_summary.py and is not changed here). From the decoder rows and per-latent arrays in results/r2_rows3, with
trained layer 0 read from the first rescoring run's own checks (results/r2_rows/rows_extra.json):

  1. the pool without rare latents scored at the paper's n = 8,192 wherever it has that many latents;
  2. the same comparison with the rare threshold at 0.001%, 0.01% (the rule's) and 0.1% of tokens, n = 4,096, with the
     ladder's rule applied to the remainders at each threshold;
  3. the distance from real to the nearer of the two nulls' SAEs (the smaller of gap and remainder in each window),
     with the ladder's 0.70 line applied to it;
  4. the coupled null against real and the power-matched null at each threshold and at n = 8,192.

Writes <dir>/rows3_extra.json and prints a summary.

  python experiments/r2_rows3_extra.py [--dir results/r2_rows3]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import r2_rows3_summary as s3  # noqa: E402
import r2_rows_extra as rx  # noqa: E402

THR = rx.THR
FIRST_EXTRA = ROOT / "results" / "r2_rows" / "rows_extra.json"
PAIRS = s3.PAIRS  # (random, trained)


def b(x):
    return f"{x[0]:+.3f} / {x[1]:+.3f}"


def sub(a, c):
    return [a["gamma"][i] - c["gamma"][i] for i in (2, 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "results" / "r2_rows3"))
    out = Path(ap.parse_args().dir)
    by = {}
    for f in sorted((out / "wdec").glob("*.npy")):
        name = f.stem
        kind, data, rho = s3.which(name)
        _, slopes, _ = s3.sigma_of(out, data, False)
        W = np.load(f).astype(np.float64)
        D = (W / np.linalg.norm(W, axis=1, keepdims=True)).astype(np.float32)
        z = np.load(out / "latents" / f"{name}.npz")
        le, fr = z["live_eval"].astype(bool), z["freq"]
        by[(kind, data)] = {
            "run": name, "kind": kind, "data": data, "rho": rho, "n_all": int(le.sum()),
            "all_8192": rx.g(D, le, 8192, slopes), "firing_8192": rx.g(D, le & (fr >= 1e-4), 8192, slopes),
            "thr": {f"{t:g}": {"n_rare": int((le & (fr < t)).sum()), "firing_4096": rx.g(D, le & (fr >= t), 4096, slopes)}
                    for t in THR}}
        del W, D
    for e in json.loads(FIRST_EXTRA.read_text()).values():  # trained layer 0, first rescoring run
        if e["layer"] == 0 and e["kind"] in ("R", "Z", "N"):
            by[(e["kind"], "L0")] = {k: e[k] for k in ("kind", "rho", "n_all", "all_8192", "firing_8192", "thr")} | {"data": "L0"}

    res = {"saes": {f"{k}|{d}": e for (k, d), e in by.items()}, "n8192": {}, "thresholds": {}, "nearer_null": {},
           "coupled": {}}
    data_all = s3.LADDER + ["L0"]

    print("1. n = 8,192, ranks 31-450 / 101-1000: all live | rare latents left out (pool)")
    for d in data_all:
        for k in "RZNC":
            if (k, d) in by:
                e = by[(k, d)]
                f = e["firing_8192"]
                print(f"  {d:6s} {k}: {e['all_8192']['gamma'][2]:.3f} / {e['all_8192']['gamma'][3]:.3f} | "
                      f"{f['gamma'][2]:.3f} / {f['gamma'][3]:.3f} ({f['n_pool']}{', SHORT' if f['short'] else ''})")
        R, Z, N = (by.get((k, d)) for k in "RZN")
        r = {}
        for q, A in (("gap", Z), ("remainder", N)):
            ok = not (A["firing_8192"]["short"] or R["firing_8192"]["short"])
            r[q] = {"all": sub(A["all_8192"], R["all_8192"]), "firing": sub(A["firing_8192"], R["firing_8192"]) if ok else None}
            print(f"  {d} {q}: all {b(r[q]['all'])}; rare left out " + (b(r[q]["firing"]) if ok else "n/a (pool below 8,192)"))
        res["n8192"][d] = r
    for rnd, tr in PAIRS:
        x, y = res["n8192"][rnd]["remainder"]["firing"], res["n8192"][tr]["remainder"]["firing"]
        if x and y:
            v = s3.ladder_rule(x, y)
            res["n8192"][f"{rnd} vs {tr}"] = {"ratio": [x[i] / y[i] for i in (0, 1)], "verdict": v}
            print(f"  {rnd} against {tr}, rare left out, n = 8,192: ratio {x[0] / y[0]:.2f} / {x[1] / y[1]:.2f} -> {v}")
        else:
            print(f"  {rnd} against {tr}, rare left out, n = 8,192: n/a (a pool is below 8,192)")

    print("2. rare threshold, n = 4,096, pool without rare latents")
    for t in THR:
        key = f"{t:g}"
        row = {}
        for d in data_all:
            R, Z, N = (by[(k, d)]["thr"][key] for k in "RZN")
            gap, rem = sub(Z["firing_4096"], R["firing_4096"]), sub(N["firing_4096"], R["firing_4096"])
            sh = [k for k, y in zip("RZN", (R, Z, N)) if y["firing_4096"]["short"]]
            row[d] = {"gap": gap, "remainder": rem, "n_rare": {k: y["n_rare"] for k, y in zip("RZN", (R, Z, N))},
                      "short": sh, "nearer": [min(gap[i], rem[i]) for i in (0, 1)]}
            print(f"  below {100 * t:g}% {d:6s}: rare out R {R['n_rare']}, Z {Z['n_rare']}, N {N['n_rare']}; gap {b(gap)}; "
                  f"remainder {b(rem)}" + (f"  SHORT {sh}" if sh else ""))
        for rnd, tr in PAIRS:
            x, y = row[rnd]["remainder"], row[tr]["remainder"]
            v = s3.ladder_rule(x, y)
            xn, yn = row[rnd]["nearer"], row[tr]["nearer"]
            vn = s3.ladder_rule(xn, yn)
            row[f"{rnd} vs {tr}"] = {"ratio": [x[i] / y[i] for i in (0, 1)], "verdict": v,
                                     "nearer_ratio": [xn[i] / yn[i] for i in (0, 1)], "nearer_verdict": vn}
            print(f"    {rnd} against {tr}: remainder ratio {x[0] / y[0]:.2f} / {x[1] / y[1]:.2f} -> {v}; "
                  f"nearer null {b(xn)} against {b(yn)}, ratio {xn[0] / yn[0]:.2f} / {xn[1] / yn[1]:.2f} -> {vn}")
        res["thresholds"][key] = row

    print("3. the coupled null at layer 0: C, R, N in ranks 31-450 / 101-1000; C - R; share of the remainder left")
    C = by.get(("C", "L0"))
    if C is not None:
        for label, pick in [("n 8,192 all live", lambda e: e["all_8192"]), ("n 8,192 rare out", lambda e: e["firing_8192"])] + [
                (f"n 4,096 below {100 * t:g}% out", (lambda e, t=t: e["thr"][f"{t:g}"]["firing_4096"])) for t in THR]:
            c, r, n = (pick(by[(k, "L0")]) for k in "CRN")
            cr, nr = sub(c, r), sub(n, r)
            res["coupled"][label] = {"C": c["gamma"][2:], "R": r["gamma"][2:], "N": n["gamma"][2:], "C_minus_R": cr,
                                     "share_left": [cr[i] / nr[i] for i in (0, 1)], "short": bool(c["short"] or n["short"])}
            print(f"  {label:26s}: C {c['gamma'][2]:.3f} / {c['gamma'][3]:.3f}, R {r['gamma'][2]:.3f} / {r['gamma'][3]:.3f}, "
                  f"N {n['gamma'][2]:.3f} / {n['gamma'][3]:.3f}; C - R {b(cr)}; of N - R {cr[0] / nr[0]:.2f} / {cr[1] / nr[1]:.2f}"
                  + ("  SHORT" if res["coupled"][label]["short"] else ""))
    (out / "rows3_extra.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
