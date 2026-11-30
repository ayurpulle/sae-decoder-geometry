"""FVU-versus-k at layer 13: real SAEs against the stored null SAEs.

Uses stored runs only (no training). Three parts:

1. The measured curves: real, the equal-power null (16 active atoms, dense
   share 0.43) and the Gaussian null, at k = 8..128, with live counts and the
   slope ratio in the two bulk windows.
2. The three generator settings (8, 16, 32 active atoms) at k = 40, the only k
   at which all three were trained.
3. A two-part allocation model, calibrated on the 16-atom curve and tested on
   the stored k = 40 points of the other settings, used to extrapolate what the
   8- and 32-atom curves would look like. This part is a prediction, not a
   measurement.

Output: results/r2/pilot_power/fvu_curve_check.json
"""
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "r2", "pilot_power", "fvu_curve_check.json")
WIN = ["(3, 50)", "(10, 150)", "(30, 450)", "(100, 1000)"]
KS = [8, 16, 24, 32, 40, 48, 64, 128]


def load():
    rows = []
    for f in sorted(glob.glob(os.path.join(ROOT, "results", "r2", "runs_*.jsonl"))):
        tag = os.path.basename(f)[5:-6]
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                r["_f"] = tag
                rows.append(r)
    return [r for r in rows if r.get("dataset") == "gemma-2-2b_L13" and "fvu_eval" in r]


def by_k(rows):
    out = {}
    for r in rows:
        out.setdefault(r["k"], []).append(r)
    return out


def mean(rs, key):
    return float(np.mean([r[key] for r in rs]))


def gam(rs):
    return [float(np.mean([r["gamma_fixed"][w] for r in rs])) for w in WIN]


# ---------------------------------------------------------------- model
def dense_curve(gauss_fvu):
    """FVU of a Gaussian source coded with m active latents, m >= 0.

    Measured at m = 8..128 (Gaussian-null SAEs); 1 at m = 0; in between and
    beyond, interpolated linearly in log2(1 + m)."""
    xs = np.log2(1.0 + np.array([0] + KS, dtype=float))
    ys = np.array([1.0] + [gauss_fvu[k] for k in KS])

    def g(m):
        return np.interp(np.log2(1.0 + np.asarray(m, dtype=float)), xs, ys)

    return g


def model_fvu(k, L, rho, g, M=8192, n_tok=20000, seed=0):
    """Per token: n ~ Binomial(M, L/M) active atoms with energies z^2 / L.
    The code keeps the j strongest atoms and spends k - j latents on the dense
    share, j chosen per token to minimise the residual."""
    rng = np.random.default_rng(seed)
    n = rng.binomial(M, L / M, size=n_tok)
    nmax = int(n.max())
    z2 = rng.standard_normal((n_tok, nmax)) ** 2
    z2[np.arange(nmax)[None, :] >= n[:, None]] = 0.0
    z2 = -np.sort(-z2, axis=1)                       # strongest first
    tail = z2.sum(1, keepdims=True) - np.cumsum(z2, axis=1)  # left out after keeping j+1
    tail = np.concatenate([z2.sum(1, keepdims=True), tail], axis=1) / L  # j = 0..nmax
    js = np.arange(0, min(k, nmax) + 1)
    cost = (1 - rho) * tail[:, js] + rho * g(k - js)[None, :]
    return float(cost.min(1).mean())


def main():
    rows = load()
    real = by_k([r for r in rows if r["_f"] == "real" and r["cond"] == "real"])
    gaus = by_k([r for r in rows if r["_f"] == "real" and r["cond"] == "gaussian"])
    null = by_k([r for r in rows if r["_f"] == "sparse2" and r.get("rho") == 0.43])

    res = {"note": "stored runs only; layer 13, width 16,384; windows " + ", ".join(WIN)}
    curve = []
    print(" k   FVU real  null16  diff   gauss | live real / null | gamma 31-450, 101-1000: real, null")
    for k in KS:
        fr, fn, fg = mean(real[k], "fvu_eval"), mean(null[k], "fvu_eval"), mean(gaus[k], "fvu_eval")
        gr, gn = gam(real[k]), gam(null[k])
        row = dict(k=k, fvu_real=fr, fvu_null=fn, fvu_gauss=fg, diff=fn - fr,
                   live_real=[r["n_live"] for r in real[k]], live_null=[r["n_live"] for r in null[k]],
                   real_short=bool(real[k][0].get("fixed_n_short")), gamma_real=gr, gamma_null=gn,
                   seed_sd_real=float(np.std([r["fvu_eval"] for r in real[k]], ddof=1)))
        curve.append(row)
        print(f"{k:3d}   {fr:.3f}    {fn:.3f}  {fn - fr:+.3f}  {fg:.3f} | "
              f"{int(np.mean(row['live_real'])):5d} / {int(np.mean(row['live_null'])):5d} | "
              f"{gr[2]:.3f} {gr[3]:.3f}   {gn[2]:.3f} {gn[3]:.3f}")
    res["curve"] = curve
    d = np.array([c["diff"] for c in curve])
    res["rms_all_k"] = float(np.sqrt((d ** 2).mean()))
    res["rms_k_ge_16"] = float(np.sqrt((d[1:] ** 2).mean()))
    print(f"RMS FVU difference: all k {res['rms_all_k']:.3f}; k >= 16 {res['rms_k_ge_16']:.3f}")
    step = lambda key, a, b: curve[KS.index(b)][key] - curve[KS.index(a)][key]
    res["per_doubling"] = {f"{a}->{b}": dict(real=step("fvu_real", a, b), null=step("fvu_null", a, b))
                           for a, b in [(8, 16), (16, 32), (32, 64), (64, 128)]}
    print("FVU change per doubling (real, null):",
          {k: (round(v["real"], 3), round(v["null"], 3)) for k, v in res["per_doubling"].items()})

    # ---- settings at k = 40
    print("\nGenerator settings at k = 40 (real FVU %.3f, gamma %.3f %.3f)" % (
        curve[4]["fvu_real"], curve[4]["gamma_real"][2], curve[4]["gamma_real"][3]))
    sets = []
    for r in rows:
        if r["k"] != 40 or r["_f"] not in ("robust", "pmatch") or "gamma_fixed" not in r:
            continue
        s = r.get("setting") or {}
        if s.get("M") != 8192 or s.get("overflow") or not r.get("rho") or s.get("ds", 0) != 0:
            continue
        kind = "power-matched" if r["cond"] == "sparse_pmatch" else "equal-power"
        row = dict(kind=kind, L=s["L"], rho=r["rho"], fvu=r["fvu_eval"], fvu_target=r.get("fvu_target"),
                   matched=r.get("matched"), n_live=r["n_live"], gamma=[r["gamma_fixed"][w] for w in WIN])
        sets.append(row)
    sets.sort(key=lambda x: (x["kind"], x["L"]))
    for s in sets:
        print(f"  {s['kind']:13s} L={s['L']:2d} rho={s['rho']:.2f} FVU={s['fvu']:.3f} "
              f"(target {s['fvu_target']}, matched {s['matched']}) gamma {s['gamma'][2]:.3f} {s['gamma'][3]:.3f}")
    res["settings_k40"] = sets

    # ---- allocation model
    g = dense_curve({k: mean(gaus[k], "fvu_eval") for k in KS})
    raw16 = np.array([model_fvu(k, 16, 0.43, g) for k in KS])
    meas16 = np.array([c["fvu_null"] for c in curve])
    off = float((meas16[1:] - raw16[1:]).mean())      # calibrated on k >= 16, L = 16 only
    res["model"] = dict(offset=off, fit16=[dict(k=k, model=float(m + off), measured=float(x))
                                           for k, m, x in zip(KS, raw16, meas16)])
    print(f"\nAllocation model, offset {off:+.3f} (calibrated on the 16-atom curve, k >= 16)")
    print("  16 atoms, model vs measured:",
          [(k, round(float(m + off), 3), round(float(x), 3)) for k, m, x in zip(KS, raw16, meas16)])
    tests = []
    for s in sets:
        if s["kind"] == "equal-power" and s["L"] != 16:
            p = model_fvu(40, s["L"], s["rho"], g) + off
            tests.append(dict(L=s["L"], rho=s["rho"], model=p, measured=s["fvu"]))
            print(f"  test at k=40, L={s['L']}: model {p:.3f}, measured {s['fvu']:.3f}")
    res["model"]["tests_k40"] = tests
    realv = np.array([c["fvu_real"] for c in curve])
    pred = {}
    for L, rho in [(8, 0.43), (16, 0.43), (32, 0.42)]:
        p = np.array([model_fvu(k, L, rho, g) for k in KS]) + off
        pred[str(L)] = dict(rho=rho, fvu=[float(x) for x in p], minus_real=[float(x) for x in p - realv],
                            rms_k_ge_L=float(np.sqrt(((p - realv)[np.array(KS) >= L] ** 2).mean())))
        print(f"  predicted L={L:2d} rho={rho}: " + " ".join(f"{x:.3f}" for x in p))
        print(f"            minus real:    " + " ".join(f"{x:+.3f}" for x in p - realv))
    print("  real:                    " + " ".join(f"{x:.3f}" for x in realv))
    res["model"]["predicted"] = pred

    # Same extrapolation with the dense share re-tuned so each setting matches real exactly at k = 40.
    print("\n  dense share tuned to match real at k = 40; difference from real at each k")
    tuned = []
    ks = np.array(KS)
    for L in [4, 8, 12, 16, 24, 32]:
        lo, hi = 0.2, 0.8
        for _ in range(30):
            mid = (lo + hi) / 2
            if model_fvu(40, L, mid, g) + off < realv[4]:
                lo = mid
            else:
                hi = mid
        rho = (lo + hi) / 2
        dd = np.array([model_fvu(k, L, rho, g) for k in KS]) + off - realv
        tuned.append(dict(L=L, rho=rho, minus_real=[float(x) for x in dd],
                          rms_all_k=float(np.sqrt((dd ** 2).mean())),
                          rms_k_ge_16=float(np.sqrt((dd[ks >= 16] ** 2).mean()))))
        print(f"  L={L:2d} rho={rho:.3f}: " + " ".join(f"{x:+.3f}" for x in dd)
              + f"   RMS all k {tuned[-1]['rms_all_k']:.3f}, k >= 16 {tuned[-1]['rms_k_ge_16']:.3f}")
    res["model"]["rho_tuned_at_k40"] = tuned
    res["model"]["caveat"] = ("Extrapolation. The model is off by -0.07 at k < L on the one curve where that "
                              "can be checked (16 atoms, k = 8), so values at k < L are lower bounds.")
    with open(OUT, "w") as f:
        json.dump(res, f, indent=1)
    print("\nwrote", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
