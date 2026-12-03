"""What the dense Gaussian share does to a null's SAE, from stored runs only (no training, CPU, seconds).

Part 1: gamma at 8,192 live latents against the dense share rho, for every stored null SAE at k = 40 that was trained
at more than one rho, or at rho = 0: the calibration runs of the reference equal-power null at eight Gemma-2-2B layers,
the generator settings at layers 13 and 0, the 32,768-atom settings, and the four datasets without a trained model.

Part 2: the latents of each SAE whose per-latent power was measured (1M tokens), split by firing rate:
  frequent  fires on more than 1% of tokens (no atom of any generator here fires on more than 0.4%)
  rare      fires on fewer than 0.01% of tokens (1 in 10,000)
  between   everything else; a latent that codes one atom fires at the atom's rate L / M (0.05% to 0.4%)
For each class: number of latents, share of latent power, active latents per token.

Writes results/r2/pilot_power/dense_share_check.json, paper/figures/tab_dense_r2.tex and paper/figures/tab_split_r2.tex.
"""
import glob
import json
import os
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R2 = ROOT / "results" / "r2"
WIN = ["(3, 50)", "(10, 150)", "(30, 450)", "(100, 1000)"]
FREQ_HI, FREQ_LO = 1e-2, 1e-4


def rows(path):
    """Rows of a jsonl file, the last row per run name kept (reruns overwrite)."""
    out = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[(r.get("run"), r.get("step"))] = r
    return list(out.values())


def g4(r):
    return [float(r["gamma_fixed"][w]) for w in WIN]


def mean4(rs):
    return [float(np.mean([r["gamma_fixed"][w] for r in rs])) for w in WIN]


def entry(r, label=None):
    sp = r.get("sparse") or {}
    return {"run": r["run"], "rho": r.get("rho"), "M": sp.get("M"), "L": sp.get("L"), "fvu": float(r["fvu_eval"]),
            "n_live": int(r["n_live"]), "short": bool(r.get("fixed_n_short")), "gamma": g4(r), "seed": r.get("seed"),
            "label": label}


def part1():
    real = rows(R2 / "runs_real.jsonl")
    sp2 = [r for r in rows(R2 / "runs_sparse2.jsonl") if r["k"] == 40]
    rob = [r for r in rows(R2 / "runs_robust.jsonl") if r["k"] == 40 and r.get("cond") == "sparse_generator"]
    pm2 = rows(ROOT / "results" / "r2_pm2" / "runs_pmatch2.jsonl")
    lad = rows(R2 / "runs_ladder.jsonl")
    out = {"layers": {}, "settings": {}, "ladder": {}}

    def real_mean(layer):
        rs = [r for r in real if r.get("cond") == "real" and r.get("layer") == layer and r["k"] == 40
              and r.get("step") == "Q1"]
        seeds = sorted({r["seed"] for r in rs})
        rs = [next(r for r in rs if r["seed"] == s) for s in seeds]
        return {"gamma": mean4(rs), "fvu": float(np.mean([r["fvu_eval"] for r in rs])), "n_seeds": len(rs)}

    def gauss_mean(layer):
        rs = [r for r in real if r.get("cond") == "gaussian" and r.get("layer") == layer and r["k"] == 40
              and r.get("step") == "Q1"]
        seeds = sorted({r["seed"] for r in rs})
        rs = [next(r for r in rs if r["seed"] == s) for s in seeds]
        return {"gamma": mean4(rs), "fvu": float(np.mean([r["fvu_eval"] for r in rs])), "n_seeds": len(rs)} if rs else None

    # reference equal-power null, eight layers: rho = 0, the intermediate calibration run, the matched share (seed 0)
    for layer in sorted({r["layer"] for r in sp2}):
        rs = sorted([r for r in sp2 if r["layer"] == layer and r["seed"] == 0], key=lambda r: r["rho"])
        m2 = [r for r in sp2 if r["layer"] == layer and r["rho"] == rs[-1]["rho"]]
        out["layers"][layer] = {"real": real_mean(layer), "gauss": gauss_mean(layer), "null": [entry(r) for r in rs],
                                "matched_two_seed_mean": mean4(m2)}
    # generator settings at layers 13 and 0
    for layer in (13, 0):
        d = {}
        for r in rob:
            if r["layer"] != layer:
                continue
            sp = r["sparse"]
            key = f"M{sp['M']}_L{int(sp['L'])}" + ("_overflow" if sp.get("overflow") else "")
            d.setdefault(key, []).append(entry(r))
        for key in d:
            d[key].sort(key=lambda e: e["rho"])
        out["settings"][layer] = d
    # 32,768 atoms, layer 13: equal-power seeds 1 and 2 at rho = 0, power-matched at rho = 0 and 0.34
    pm = [r for r in pm2 if r["layer"] == 13 and (r.get("sparse") or {}).get("M") == 32768]
    out["m32768"] = {"equal_power_rho0_seeds12": [entry(r) for r in pm if r["cond"] == "sparse"],
                     "power_matched": sorted([entry(r) for r in pm if r["cond"] == "sparse_pmatch"],
                                             key=lambda e: (e["rho"], e["seed"]))}
    # without a trained model: reference equal-power null, calibration run and accepted run
    for ds in ("ladder-embT", "ladder-embR", "ladder-rand_L0", "ladder-rand_L13"):
        rs = [r for r in lad if r["dataset"] == ds]
        re_ = [r for r in rs if r["cond"] == "real" and r.get("step") == "real" and r.get("k") == 40]
        nz = sorted([r for r in rs if r["cond"] == "sparse2" and r.get("seed") == 0], key=lambda r: r["rho"])
        out["ladder"][ds] = {"real": {"gamma": mean4(re_), "fvu": float(np.mean([r["fvu_eval"] for r in re_])),
                                      "n_seeds": len(re_)},
                             "null": [entry(r, r.get("step")) for r in nz]}
    return out


def split(path):
    z = np.load(path)
    live = z["live"]
    f, pi, rq = z["freq"][live], z["pi"][live], z["rayleigh"][live]
    tot = pi.sum()
    hi, lo = f > FREQ_HI, f < FREQ_LO
    mid = ~hi & ~lo
    top = np.argsort(-pi)[: max(1, int(round(0.01 * live.sum())))]
    d = {"n_live": int(live.sum()), "top1pct_power": float(pi[top].sum() / tot),
         "top1pct_frequent": int(hi[top].sum()), "n_top1pct": int(len(top))}
    for name, m in (("frequent", hi), ("between", mid), ("rare", lo)):
        d[name] = {"n": int(m.sum()), "frac": float(m.mean()), "power": float(pi[m].sum() / tot),
                   "active_per_token": float(f[m].sum()),
                   "median_freq": float(np.median(f[m])) if m.any() else None,
                   "median_rq": float(np.median(rq[m])) if m.any() else None}
    if "live_eval" in z.files:  # the pool the paper's gamma is drawn from: fired at least once on the eval split
        le = z["live_eval"]
        d["eval_live"] = {"n": int(le.sum()), "rare": int((le & (z["freq"] < FREQ_LO)).sum()),
                          "frequent": int((le & (z["freq"] > FREQ_HI)).sum())}
    return d


def part2():
    P = {}
    pw = R2 / "power"
    pmd = R2 / "power_pmatch"
    pm2 = ROOT / "results" / "r2_pm2" / "power_pmatch"
    cpl = ROOT / "results" / "r2_cpl" / "power_coupled"
    ldd = R2 / "power_ladder"
    g = "gemma-2-2b"
    tail = ".hook_resid_post__sparse__w16384__k40__s{s}__ds{ds}__M{M}__L{L}__halfnormal__rho{rho}"

    def one(d, model, layer, s, M, L, rho, D=None, ds=0):
        n = f"{model}__blocks.{layer}" + tail.format(s=s, ds=ds, M=M, L=L, rho=rho) + (f"__D{D}" if D else "") + ".npz"
        return split(d / n)

    def seeds(fn, ss):
        ds = [fn(s) for s in ss]
        m = {"n_live": float(np.mean([d["n_live"] for d in ds])),
             "top1pct_power": float(np.mean([d["top1pct_power"] for d in ds])), "n_seeds": len(ds)}
        for c in ("frequent", "between", "rare"):
            m[c] = {k: float(np.mean([d[c][k] for d in ds])) for k in ("n", "frac", "power", "active_per_token")}
        return m

    for layer, rho in ((13, "0.4300"), (0, "0.1300")):
        P[f"L{layer}_real"] = split(pw / f"{g}__blocks.{layer}.hook_resid_post__real__w16384__k40__s0.npz")
        P[f"L{layer}_equal"] = one(pw, g, layer, 0, 8192, 16, rho)
        dname = f"pmV1L{layer}M8192ds0"
        P[f"L{layer}_pmatch"] = seeds(lambda s: one(pmd if s == 0 else pm2, g + "-sig", layer, s, 8192, 16, rho, dname),
                                      (0, 1, 2))
    P["L13_pmatch_L8"] = one(pmd, g + "-sig", 13, 0, 8192, 8, "0.4300", "pmV1L13M8192ds0")
    P["L13_pmatch_L32"] = one(pmd, g + "-sig", 13, 0, 8192, 32, "0.4200", "pmV1L13M8192ds0")
    P["L13_pmatch_M32768_rho0"] = one(pm2, g + "-sig", 13, 0, 32768, 16, "0.0000", "pmV1L13M32768ds0")
    P["L13_pmatch_M32768"] = seeds(lambda s: one(pm2, g + "-sig", 13, s, 32768, 16, "0.3400", "pmV1L13M32768ds0"),
                                   (0, 1, 2))
    P["L0_coupled_w04"] = one(cpl, g + "-sig", 0, 0, 8192, 16, "0.1300", "cplL0w04")
    for ds, layer, rho, tag in (("embT", 0, "0.0500", "ladembT"), ("embR", 0, "0.1200", "ladembR"),
                                ("rand", 0, "0.4000", "ladrandL0"), ("rand", 13, "0.8600", "ladrandL13")):
        key = ds if ds.startswith("emb") else f"randL{layer}"
        P[f"{key}_real"] = split(pw / f"ladder-{ds}__blocks.{layer}.hook_resid_post__real__w16384__k40__s0.npz")
        P[f"{key}_pmatch"] = one(ldd, f"ladder-{ds}", layer, 0, 8192, 16, rho, f"{tag}M8192ds0")
    return P


def f3(x):
    return f"{x:.2f}"


def tex_dense(p1):
    L = []
    add = L.append

    def row(first, src, M, Lc, rho, fvu, live, g, mark=""):
        add(f"{first} & {src} & {M} & {Lc} & {rho}{mark} & {fvu:.3f} & {live} & " + " & ".join(f3(x) for x in g) + r" \\")

    def null_rows(first, src, es, matched_rho, short_note=True):
        for i, e in enumerate(es):
            mark = "$^{m}$" if matched_rho is not None and abs(e["rho"] - matched_rho) < 1e-9 else ""
            live = f"{e['n_live']:,}" + ("$^{s}$" if e["short"] else "")
            row(first if i == 0 else "", src if i == 0 else "", f"{e['M']:,}" if i == 0 else "",
                int(e["L"]) if i == 0 else "", f"{e['rho']:.2f}", e["fvu"], live, e["gamma"], mark)

    for layer in (13, 0):
        d = p1["layers"][layer]
        row(f"layer {layer}", "real", "--", "--", "--", d["real"]["fvu"], "", d["real"]["gamma"])
        ref = d["null"]
        null_rows("", "equal variance", ref, ref[-1]["rho"])
        st = p1["settings"][layer]
        for key in ("M8192_L8", "M8192_L32", "M4096_L16", "M32768_L16"):
            if key not in st:
                continue
            es = st[key]
            matched = es[-1]["rho"] if not (layer == 0 and key == "M32768_L16") else None
            null_rows("", "equal variance", es, matched)
        if layer == 13:
            e = st["M8192_L16_overflow"][0]
            row("", "equal variance, overflow", f"{e['M']:,}", int(e["L"]), f"{e['rho']:.2f}", e["fvu"], f"{e['n_live']:,}",
                e["gamma"], "$^{m}$")
            pm = [e for e in p1["m32768"]["power_matched"] if e["seed"] == 0]
            null_rows("", "variance matched", pm, pm[-1]["rho"])
        gz = d["gauss"]
        row("", "Gaussian", "--", "--", "1", gz["fvu"], "", gz["gamma"])
        add(r"\midrule")
    names = {"ladder-embT": "trained emb.", "ladder-embR": "random emb.", "ladder-rand_L0": "random block 0",
             "ladder-rand_L13": "random block 13"}
    for ds, nm in names.items():
        d = p1["ladder"][ds]
        row(nm, "real", "--", "--", "--", d["real"]["fvu"], "", d["real"]["gamma"])
        acc = [e for e in d["null"] if e["label"] == "v0"][0]["rho"]
        null_rows("", "equal variance", d["null"], acc)
    head = (r"\begin{tabular}{l l r r l r r rrrr}" "\n" r"\toprule" "\n"
            r" & & & & & & & \multicolumn{4}{c}{$\gamma$ at 8,192 live latents} \\" "\n" r"\cmidrule(lr){8-11}" "\n"
            r"data & source & $M$ & $L$ & $\rho$ & FVU & live & 4--50 & 11--150 & 31--450 & 101--1000 \\" "\n" r"\midrule")
    return ("% generated by experiments/dense_share_check.py from results/r2/runs_real.jsonl, runs_sparse2.jsonl, "
            "runs_robust.jsonl,\n% runs_ladder.jsonl and results/r2_pm2/runs_pmatch2.jsonl\n" + head + "\n" + "\n".join(L)
            + "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")


def tex_split(p2):
    def cell(d, c, keys=("n", "power", "active_per_token")):
        n = f"{d[c]['n']:,.0f}"
        return f"{n} & {d[c]['power']:.2f} & {d[c]['active_per_token']:.1f}"

    def row(name, d):
        rare = d["rare"]
        pct = 100 * rare["frac"]
        return (f"{name} & {d['n_live']:,.0f} & {cell(d, 'frequent')} & {cell(d, 'between')} & {rare['n']:,.0f} & "
                f"{pct:.1f}\\% & {d['top1pct_power']:.2f} \\\\" if 0 < pct < 1 else
                f"{name} & {d['n_live']:,.0f} & {cell(d, 'frequent')} & {cell(d, 'between')} & {rare['n']:,.0f} & "
                f"{pct:.0f}\\% & {d['top1pct_power']:.2f} \\\\")

    order = [("\\emph{layer 13}", None), ("real", "L13_real"), ("equal variance, $\\rho=0.43$", "L13_equal"),
             ("variance matched, $\\rho=0.43$ (3 seeds)", "L13_pmatch"), ("variance matched, $L=8$", "L13_pmatch_L8"),
             ("variance matched, $L=32$", "L13_pmatch_L32"),
             ("variance matched, $M=32{,}768$, $\\rho=0.34$ (3 seeds)", "L13_pmatch_M32768"),
             ("variance matched, $M=32{,}768$, $\\rho=0$", "L13_pmatch_M32768_rho0"),
             ("\\emph{layer 0}", None), ("real", "L0_real"), ("equal variance, $\\rho=0.13$", "L0_equal"),
             ("variance matched, $\\rho=0.13$ (3 seeds)", "L0_pmatch"), ("coupled ($w=0.4$), $\\rho=0.13$", "L0_coupled_w04"),
             ("\\emph{random embeddings}", None), ("real", "embR_real"), ("variance matched, $\\rho=0.12$", "embR_pmatch"),
             ("\\emph{random block 0}", None), ("real", "randL0_real"), ("variance matched, $\\rho=0.40$", "randL0_pmatch")]
    L = []
    for name, key in order:
        if key is None:
            if L:
                L.append(r"\midrule")
            L.append(name + r" \\")
        else:
            L.append(row(name, p2[key]))
    head = (r"\begin{tabular}{l r rrr rrr rr r}" "\n" r"\toprule" "\n"
            r" & & \multicolumn{3}{c}{frequent ($>1\%$ of tokens)} & \multicolumn{3}{c}{between} & "
            r"\multicolumn{2}{c}{rare ($<0.01\%$)} & top 1\% \\" "\n"
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-10}" "\n"
            r"SAE & live & $n$ & variance & act. & $n$ & variance & act. & $n$ & of live & variance \\" "\n" r"\midrule")
    return ("% generated by experiments/dense_share_check.py from the per-latent power files in results/r2/power*, "
            "results/r2_pm2/power_pmatch\n% and results/r2_cpl/power_coupled\n" + head + "\n" + "\n".join(L) + "\n"
            + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n")


def main():
    p1, p2 = part1(), part2()
    out = {"windows": WIN, "freq_thresholds": {"frequent_above": FREQ_HI, "rare_below": FREQ_LO}, "gamma_by_rho": p1,
           "latent_split": p2}
    dst = R2 / "pilot_power" / "dense_share_check.json"
    dst.write_text(json.dumps(out, indent=1))
    (ROOT / "paper" / "figures" / "tab_dense_r2.tex").write_text(tex_dense(p1))
    (ROOT / "paper" / "figures" / "tab_split_r2.tex").write_text(tex_split(p2))

    print("PART 1: bulk gamma (ranks 31-450 / 101-1000) of the reference equal-power null against rho, seed 0")
    for layer, d in p1["layers"].items():
        r = d["real"]["gamma"]
        s = "  ".join(f"rho {e['rho']:.2f}: {e['gamma'][2]:.3f}/{e['gamma'][3]:.3f} (FVU {e['fvu']:.3f}, live {e['n_live']})"
                      for e in d["null"])
        n0, nm = d["null"][0]["gamma"], d["null"][-1]["gamma"]
        print(f" L{layer:>2}: real {r[2]:.3f}/{r[3]:.3f} | {s} | change {nm[2]-n0[2]:+.3f}/{nm[3]-n0[3]:+.3f} | "
              f"gap at rho 0 {n0[2]-r[2]:.3f}/{n0[3]-r[3]:.3f}, matched {nm[2]-r[2]:.3f}/{nm[3]-r[3]:.3f}")
    for layer, st in p1["settings"].items():
        r = p1["layers"][layer]["real"]["gamma"]
        for key, es in st.items():
            print(f" L{layer} {key}: " + "  ".join(
                f"rho {e['rho']:.2f}: {e['gamma'][2]:.3f}/{e['gamma'][3]:.3f} (FVU {e['fvu']:.3f}, live {e['n_live']}"
                f"{', short' if e['short'] else ''})" for e in es))
    print(" 32,768 atoms, power matched:", [(e["rho"], e["seed"], round(e["gamma"][2], 3), round(e["gamma"][3], 3),
                                             round(e["fvu"], 3)) for e in p1["m32768"]["power_matched"]])
    for ds, d in p1["ladder"].items():
        print(f" {ds}: real {d['real']['gamma'][2]:.3f}/{d['real']['gamma'][3]:.3f} | " + "  ".join(
            f"rho {e['rho']:.2f} [{e['label']}]: {e['gamma'][2]:.3f}/{e['gamma'][3]:.3f} (FVU {e['fvu']:.3f})"
            for e in d["null"]))
    # is real flatter than the null at every stored rho, both bulk windows?
    worst = []
    for layer, d in p1["layers"].items():
        r = d["real"]["gamma"]
        for e in d["null"]:
            worst.append((min(e["gamma"][2] - r[2], e["gamma"][3] - r[3]), layer, e["rho"]))
    for layer, st in p1["settings"].items():
        r = p1["layers"][layer]["real"]["gamma"]
        for key, es in st.items():
            for e in es:
                worst.append((min(e["gamma"][2] - r[2], e["gamma"][3] - r[3]), layer, key, e["rho"]))
    print(" smallest null - real over all stored equal-power rows, bulk windows:", sorted(worst)[:4])
    print("PART 2: latents by firing rate (frequent > 1% of tokens, rare < 0.01%)")
    for k, d in p2.items():
        ev = d.get("eval_live")
        print(f" {k:26s} live {d['n_live']:>7.0f} | frequent n {d['frequent']['n']:>5.0f} power {d['frequent']['power']:.3f} "
              f"act {d['frequent']['active_per_token']:.1f} | between n {d['between']['n']:>6.0f} power "
              f"{d['between']['power']:.3f} act {d['between']['active_per_token']:.1f} | rare n {d['rare']['n']:>6.0f} "
              f"({d['rare']['frac']:.3f}) power {d['rare']['power']:.4f} | top1% {d['top1pct_power']:.3f}"
              + (f" | eval-live {ev['n']}, rare among them {ev['rare']} ({ev['rare']/ev['n']:.3f})" if ev else ""))
    print("wrote", dst)


if __name__ == "__main__":
    main()
