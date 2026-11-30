"""Checks on the rare-latent result that were chosen after it was seen (descriptive; the rule is applied by
r2_rows_summary.py and is not changed here). From the decoder rows and per-latent arrays in results/r2_rows:

  1. the pool without rare latents scored at the paper's n = 8,192 wherever it has that many latents;
  2. the same comparison with the rare threshold at 0.001%, 0.01% (the rule's) and 0.1% of tokens, n = 4,096;
  3. each latent's largest cosine with a dictionary atom, as a distribution, by class;
  4. spread of gamma over the four draws.

Writes <dir>/rows_extra.json and prints a summary.

  python experiments/r2_rows_extra.py [--dir results/r2_rows]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import r2_common as rc  # noqa: E402
import r2_rows_summary as rs  # noqa: E402

OUT = ROOT / "results" / "r2_rows"
WIN = rs.WIN
THR = [1e-5, 1e-4, 1e-3]


def g(D, mask, n, slopes):
    cs = rc._cloud_stats(D, mask, 40, 0, n, slopes)
    return {"n_pool": int(mask.sum()), "short": bool(cs["fixed_n_short"]),
            "gamma": [float(cs["gamma_fixed"][w]) for w in WIN], "sd": [float(cs["gamma_fixed_sd"][w]) for w in WIN]}


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(OUT))
    OUT = Path(ap.parse_args().dir)
    res, by = {}, {}
    for f in sorted((OUT / "wdec").glob("*.npy")):
        name = f.stem
        kind, layer, rho = rs.kind_of(name)
        cov, slopes, _ = rs.sigma_of(OUT, layer, None)
        W = np.load(f).astype(np.float64)
        D = (W / np.linalg.norm(W, axis=1, keepdims=True)).astype(np.float32)
        z = np.load(OUT / "latents" / f"{name}.npz")
        le, fr = z["live_eval"].astype(bool), z["freq"]
        e = {"kind": kind, "layer": layer, "rho": rho, "n_all": int(le.sum()),
             "all_8192": g(D, le, 8192, slopes), "firing_8192": g(D, le & (fr >= 1e-4), 8192, slopes),
             "thr": {f"{t:g}": {"n_rare": int((le & (fr < t)).sum()), "firing_4096": g(D, le & (fr >= t), 4096, slopes)}
                     for t in THR}}
        if kind != "R":
            U, _ = rs.atoms_of(OUT, name, cov)
            best, _ = rs.match(D, U)
            cls = {"between": le & (fr >= 1e-4) & (fr <= 1e-2), "rare": le & (fr < 1e-4), "frequent": le & (fr > 1e-2)}
            e["cos"] = {k: {"n": int(m.sum()), "median": float(np.median(best[m])) if m.any() else None,
                            "share_ge": {str(c): float((best[m] >= c).mean()) if m.any() else None
                                         for c in (0.5, 0.7, 0.9, 0.99)}} for k, m in cls.items()}
        res[name] = e
        by[(kind, layer)] = e
    (OUT / "rows_extra.json").write_text(json.dumps(res, indent=1))

    b = lambda x: f"{x[2]:.3f} / {x[3]:.3f}"  # noqa: E731
    print("1. n = 8,192, ranks 31-450 / 101-1000: all live | rare latents left out (pool)")
    for (kind, layer), e in sorted(by.items(), key=lambda kv: (-kv[0][1], kv[0][0])):
        f = e["firing_8192"]
        print(f"  L{layer:<2} {kind:2s}: {b(e['all_8192']['gamma'])} | {b(f['gamma'])} ({f['n_pool']}{', SHORT' if f['short'] else ''})"
              f"   draw sd {max(e['all_8192']['sd'][2:]):.3f} / {max(f['sd'][2:]):.3f}")
    layers = sorted({L for _, L in by}, reverse=True)
    for layer in layers:
        R, Z, N = by.get(("R", layer)), by.get(("Z", layer)), by.get(("N", layer))
        for q, A in (("gap", Z), ("remainder", N)):
            if A is None or R is None:
                continue
            ok = not (A["firing_8192"]["short"] or R["firing_8192"]["short"])
            a = [A["all_8192"]["gamma"][i] - R["all_8192"]["gamma"][i] for i in (2, 3)]
            f = [A["firing_8192"]["gamma"][i] - R["firing_8192"]["gamma"][i] for i in (2, 3)]
            print(f"  L{layer} {q}: all {a[0]:+.3f} / {a[1]:+.3f}; rare left out "
                  + (f"{f[0]:+.3f} / {f[1]:+.3f}" if ok else "n/a (pool below 8,192)"))
    print("2. rare threshold, n = 4,096, pool without rare latents")
    for t in THR:
        k = f"{t:g}"
        for layer in layers:
            if ("R", layer) not in by or ("Z", layer) not in by:
                continue
            R, Z = (by[(x, layer)]["thr"][k] for x in ("R", "Z"))
            N = by[("N", layer)]["thr"][k] if ("N", layer) in by else None
            gap = [Z["firing_4096"]["gamma"][i] - R["firing_4096"]["gamma"][i] for i in (2, 3)]
            sh = [x for x, y in (("R", R), ("Z", Z), ("N", N)) if y is not None and y["firing_4096"]["short"]]
            line = (f"  below {100 * t:g}% L{layer}: R {b(R['firing_4096']['gamma'])} ({R['n_rare']} out), Z "
                    f"{b(Z['firing_4096']['gamma'])} ({Z['n_rare']}); gap {gap[0]:+.3f} / {gap[1]:+.3f}")
            if N is not None:
                rem = [N["firing_4096"]["gamma"][i] - R["firing_4096"]["gamma"][i] for i in (2, 3)]
                line += f"; N {b(N['firing_4096']['gamma'])} ({N['n_rare']}), remainder {rem[0]:+.3f} / {rem[1]:+.3f}"
            print(line + (f"  SHORT {sh}" if sh else ""))
    print("3. largest cosine with an atom: median, share >= 0.5 / 0.7 / 0.9")
    for (kind, layer), e in sorted(by.items(), key=lambda kv: (-kv[0][1], kv[0][0])):
        if "cos" in e:
            print(f"  L{layer:<2} {kind:2s}: " + "; ".join(
                f"{k} (n {c['n']}) {c['median']:.2f}, {c['share_ge']['0.5']:.2f} / {c['share_ge']['0.7']:.2f} / "
                f"{c['share_ge']['0.9']:.2f}" for k, c in e["cos"].items() if c["n"]))


if __name__ == "__main__":
    main()
