"""Readings of job "couple" (experiments/r2_job_couple.py) under the rules of notes/prereg_coupled_fvuk.md.

Part 1 (layer 13). F(k) is the eval FVU; real is the three-seed mean, a null's value the mean over the SAE seeds
available for that null, setting and k (one seed for every run of this job). For a setting S and null X,
  D(k) = [F_X,S(k) - F_X,S(40)] - [F_real(k) - F_real(40)];
S FITS under X if |D(16)| <= 0.03, |D(24)| <= 0.03 and D(8) <= +0.03, otherwise DOES NOT FIT ("incomplete" when a run
is missing). The remainder N - R at k = 40 is quoted over the settings that fit under N, the gap Z - R over those that
fit under Z. Stored rows: real (runs_real.jsonl), Z at 16 atoms for every k (runs_sparse2.jsonl, step S2a), Z at 8 and
32 atoms at k = 40 (runs_robust.jsonl, step G), N at k = 40 (runs_pmatch.jsonl, results/r2_pm2/runs_pmatch2.jsonl).
Part 2 (layer 0). C = the coupled null's SAE gamma (w = 0.4: mean of three seeds), R real, N the power-matched null
(three seeds each). Per bulk window: BRACKETS if C <= R + 0.05; REDUCES if C <= R + 0.5 (N - R); else NO CHANGE.
Overall: BRACKETS if both windows bracket, NO CHANGE if either is no change, REDUCES otherwise; no verdict if the FVU
is unmatched, a seed is missing or an SAE has fewer than 8,192 live latents. w = 0.8 and the random embeddings have none.
Part 3. Token-identity share of the random model's block 0: >= 0.90 one comparison, <= 0.50 two, else overlapping.

Writes <dir>/couple_summary.json and prints the readings.  Usage: python experiments/r2_couple_summary.py [--dir D]
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R2, PM2 = ROOT / "results" / "r2", ROOT / "results" / "r2_pm2"
BULK = ["(30, 450)", "(100, 1000)"]
TOP = ["(3, 50)", "(10, 150)"]
WINDOWS = TOP + BULK
KS, K40, TOL = [8, 16, 24], 40, 0.03
BRACKET, HALF = 0.05, 0.5
ONE, TWO = 0.90, 0.50
PRED_C04 = {"(30, 450)": (0.30, 0.55), "(100, 1000)": (0.40, 0.62)}


def rows(path):
    out = []
    if not Path(path).exists():
        return out
    for line in open(path):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:  # torn last line
            continue
    return out


def dedup(rs):
    """Keep the last row of each run name."""
    return list({r["run"]: r for r in rs}.values())


def mean(rs, key, w=None):
    if not rs:
        return None
    return float(np.mean([r[key][w] if w else r[key] for r in rs]))


def gam(rs):
    return None if not rs else {w: mean(rs, "gamma_fixed", w) for w in WINDOWS}


def setting(r):
    s = r.get("setting") or {}
    return s.get("M"), s.get("L")


def part1(cpl, real, sp2, rob, pm1, pm2):
    real13 = {k: [r for r in real if r["job"] == "real" and r.get("cond") == "real" and not r.get("whitened")
                  and r["layer"] == 13 and r.get("k") == k] for k in KS + [K40]}
    assert all(len(v) == 3 for v in real13.values()), {k: len(v) for k, v in real13.items()}
    F_real = {k: mean(v, "fvu_eval") for k, v in real13.items()}
    R = gam(real13[K40])
    new = [r for r in cpl if r.get("data") == "L13"]

    def stored(null, M, L, k):
        if null == "Z" and (M, L) == (8192, 16):
            return [r for r in sp2 if r["layer"] == 13 and r.get("step") == "S2a" and r.get("k") == k]
        if null == "Z" and k == K40:
            return [r for r in rob if r.get("step") == "G" and r["layer"] == 13 and setting(r) == (M, L)
                    and not r["setting"].get("overflow")]
        if null == "N" and k == K40:
            key = f"PM|V1|L13|M{M}_L{L}|ds0"
            return ([r for r in pm1 if r.get("setting_key") == key and r.get("step") == "PM"] +
                    [r for r in pm2 if r.get("setting_key") == key and r.get("step") in ("PM", "PMSEED")])
        return []

    def runs(null, M, L, k):
        mine = [r for r in new if r["null"] == null and setting(r) == (M, L) and r["k"] == k
                and r["step"] in ("NK", "ZK", "K40")]
        return mine + stored(null, M, L, k)

    out = {"F_real": F_real, "R_gamma_k40": R, "tolerance": TOL, "settings": {}}
    for null in ("N", "Z"):
        for M, L in [(8192, 8), (8192, 12), (8192, 16), (8192, 32)] + ([(32768, 16)] if null == "N" else []):
            rs = {k: runs(null, M, L, k) for k in KS + [K40]}
            F = {k: mean(v, "fvu_eval") for k, v in rs.items()}
            s = {"null": null, "M": M, "L": L, "extra": M != 8192, "F": F, "n_seeds": {k: len(v) for k, v in rs.items()},
                 "rho": {k: sorted({r["rho"] for r in v}) for k, v in rs.items()},
                 "matched_k40": (all(r.get("matched", True) for r in rs[K40]) if rs[K40] else None),
                 "n_live": {k: [r["n_live"] for r in v] for k, v in rs.items()},
                 "gamma": {k: gam(v) for k, v in rs.items()}}
            if any(F[k] is None for k in KS + [K40]):
                s |= {"verdict": "incomplete", "missing_k": [k for k in KS + [K40] if F[k] is None]}
            else:
                D = {k: (F[k] - F[K40]) - (F_real[k] - F_real[K40]) for k in KS}
                fits = abs(D[16]) <= TOL and abs(D[24]) <= TOL and D[8] <= TOL
                s |= {"D": D, "plain_diff": {k: F[k] - F_real[k] for k in KS + [K40]}, "max_abs_D": max(abs(v) for v in D.values()),
                      "verdict": "FITS" if fits else "DOES NOT FIT",
                      "fails_at": [k for k in KS if (abs(D[k]) > TOL if k != 8 else D[k] > TOL)]}
            if s["gamma"][K40]:
                s["minus_real_k40"] = {w: s["gamma"][K40][w] - R[w] for w in BULK}
            out["settings"][f"{null}|M{M}_L{L}"] = s
    ref = {"N": "remainder_N_minus_R", "Z": "gap_Z_minus_R"}
    for null, name in ref.items():
        S = {k: v for k, v in out["settings"].items() if v["null"] == null and not v["extra"]}
        fit = {k: v for k, v in S.items() if v["verdict"] == "FITS"}
        allr = {w: [v["minus_real_k40"][w] for v in S.values() if "minus_real_k40" in v] for w in BULK}
        out[name] = {"settings_that_fit": sorted(fit, key=lambda k: S[k]["L"]),
                     "range_over_fitting": ({w: [min(v["minus_real_k40"][w] for v in fit.values()),
                                                 max(v["minus_real_k40"][w] for v in fit.values())] for w in BULK}
                                            if fit else None),
                     "range_over_all": {w: [min(x), max(x)] for w, x in allr.items() if x},
                     "complete": all(v["verdict"] != "incomplete" for v in S.values())}
    N = out["remainder_N_minus_R"]
    cmpl = [v for v in out["settings"].values() if v["null"] == "N" and not v["extra"] and v["verdict"] != "incomplete"]
    N["reference_setting_fits"] = out["settings"]["N|M8192_L16"]["verdict"]
    N["smallest_max_abs_D"] = (min(cmpl, key=lambda v: v["max_abs_D"])["L"] if cmpl else None)
    g = out["settings"]

    def v(key):
        return g[key]["verdict"]

    def d(key, k):
        return g[key].get("D", {}).get(k)
    p = {}
    p["Z L=32 does not fit, with D(16) >= +.05 (.85)"] = (None if v("Z|M8192_L32") == "incomplete" else
                                                          v("Z|M8192_L32") == "DOES NOT FIT" and d("Z|M8192_L32", 16) >= 0.05)
    for key, lab, want in [("Z|M8192_L8", "Z L=8 fits (.6)", "FITS"), ("Z|M8192_L12", "Z L=12 fits (.7)", "FITS"),
                           ("N|M8192_L32", "N L=32 does not fit (.7)", "DOES NOT FIT"),
                           ("N|M8192_L16", "N L=16 fits (.4)", "FITS"), ("N|M8192_L8", "N L=8 fits (.6)", "FITS")]:
        p[lab] = None if v(key) == "incomplete" else v(key) == want
    a, b = d("N|M8192_L16", 8), d("Z|M8192_L16", 8)
    p["D_N(8) < D_Z(8) at L=16 (.75)"] = None if a is None or b is None else a < b
    r8, r12, r16 = (g[f"N|M8192_L{L}"].get("minus_real_k40") for L in (8, 12, 16))
    p["remainder at L=12 between those at 8 and 16, both windows (.85)"] = (
        None if not (r8 and r12 and r16) else all(min(r8[w], r16[w]) <= r12[w] <= max(r8[w], r16[w]) for w in BULK))
    out["predictions"] = p
    return out


def part2(cpl, real, pm1, pm2, lad, cal):
    R_rows = [r for r in real if r["job"] == "real" and r.get("cond") == "real" and not r.get("whitened")
              and r["layer"] == 0 and r.get("k") == K40]
    key = "PM|V1|L0|M8192_L16|ds0"
    N_rows = ([r for r in pm1 if r.get("setting_key") == key and r.get("step") == "PM"] +
              [r for r in pm2 if r.get("setting_key") == key and r.get("step") == "PMSEED"])
    assert len(R_rows) == 3 and len(N_rows) == 3, (len(R_rows), len(N_rows))
    R, N = gam(R_rows), gam(N_rows)
    out = {"R": R, "N": N, "thresholds": {w: {"brackets": R[w] + BRACKET, "reduces": R[w] + HALF * (N[w] - R[w])}
                                         for w in BULK}, "dictionaries": {}}

    def one(ds, w, R, N):
        k = f"C|{ds}|w{w:g}|M8192_L16"
        rs = sorted([r for r in cpl if r.get("setting_key") == k and r["step"] in ("K40", "K40SEED")],
                    key=lambda r: r["seed"])
        c = (cal or {}).get(k)
        if not rs:
            return {"status": "not run", "calibration": c}
        C = gam(rs)
        pc = next((r["power_check"] for r in rs if r.get("power_check")), None)
        dic = rs[0]["dictionary"]
        return {"status": "run", "seeds": [r["seed"] for r in rs], "rho": sorted({r["rho"] for r in rs}),
                "fvu": [r["fvu_eval"] for r in rs], "fvu_target": rs[0]["fvu_target"],
                "matched": [bool(r["matched"]) for r in rs], "n_live": [r["n_live"] for r in rs],
                "fixed_n_short": [bool(r["fixed_n_short"]) for r in rs], "C": C,
                "C_per_seed": {r["seed"]: {x: r["gamma_fixed"][x] for x in WINDOWS} for r in rs},
                "C_sd": {x: (float(np.std([r["gamma_fixed"][x] for r in rs], ddof=1)) if len(rs) > 1 else None) for x in BULK},
                "C_minus_R": {x: C[x] - R[x] for x in WINDOWS}, "N_minus_R": {x: N[x] - R[x] for x in WINDOWS},
                "share_of_remainder_removed": {x: (N[x] - C[x]) / (N[x] - R[x]) for x in BULK},
                "calibration": c, "calibration_runs": [
                    {"rho": r["rho"], "fvu": r["fvu_eval"], "gamma": {x: r["gamma_fixed"][x] for x in BULK}}
                    for r in cpl if r.get("setting_key") == k and r["step"] == "K40CAL"],
                "atoms": {"gamma": dic["atom_cloud_gamma"], "spearman_power_rq": dic["spearman_power_rq"],
                          "share_top1pct": dic["power"]["share_top1pct"], "iterations": dic["iterations"],
                          "max_abs_diff_from_precheck": dic["max_abs_diff_from_precheck"]},
                "sae_spearman_power_rq": pc and pc["spearman_pi_rq"], "sae_top1pct_power_share": pc and pc["null"]["share_top1pct"],
                "real_top1pct_power_share": pc and pc["real"]["share_top1pct"]}

    for w in (0.4, 0.8):
        s = one("L0", w, R, N)
        if s["status"] == "run":
            s["class"] = {x: ("BRACKETS" if s["C"][x] <= out["thresholds"][x]["brackets"] else
                              "REDUCES" if s["C"][x] <= out["thresholds"][x]["reduces"] else "NO CHANGE") for x in BULK}
        out["dictionaries"][f"w={w:g}"] = s
    p = out["dictionaries"]["w=0.4"]
    if p["status"] != "run":
        out["verdict"] = "no verdict (not run)"
    elif len(p["seeds"]) < 3 or not all(p["matched"]) or any(p["fixed_n_short"]):
        out["verdict"] = "no verdict (" + ("fewer than three seeds" if len(p["seeds"]) < 3 else
                                           "FVU unmatched" if not all(p["matched"]) else "fewer than 8,192 live latents") + ")"
    else:
        cl = list(p["class"].values())
        out["verdict"] = ("BRACKETS" if all(c == "BRACKETS" for c in cl) else "NO CHANGE" if "NO CHANGE" in cl else "REDUCES")
    q, e = out["dictionaries"]["w=0.8"], {}
    if p["status"] == "run":
        e["C(0.4) in .30-.55 / .40-.62"] = all(PRED_C04[x][0] <= p["C"][x] <= PRED_C04[x][1] for x in BULK)
        e["verdict (BRACKETS .35, REDUCES .45, NO CHANGE .20)"] = out["verdict"]
        e["SAE Spearman(power, rq) >= .6 (.8)"] = (None if p["sae_spearman_power_rq"] is None
                                                   else p["sae_spearman_power_rq"] >= 0.6)
        e["top windows: coupled null's SAE steeper than real (.6)"] = all(p["C"][x] > R[x] for x in TOP)
        if q["status"] == "run":
            e["C(0.4) < C(0.8) < N in both bulk windows (.8)"] = all(p["C"][x] < q["C"][x] < N[x] for x in BULK)
    out["predictions"] = e
    # descriptive extra: random embeddings
    Re = gam([r for r in lad if r.get("rung") == "embR" and r["step"] == "real" and r.get("k") == K40])
    Ne = gam([r for r in lad if r.get("rung") == "embR" and r["step"] == "v1"])
    out["embR"] = (one("embR", 0.4, Re, Ne) | {"R": Re, "N": Ne}) if Re and Ne else {"status": "no ladder rows"}
    return out


def part3(tok, lad):
    if not tok or tok.get("status") != "done":
        return {"status": "not run", "error": (tok or {}).get("error")}
    d = tok["datasets"]
    s = d["randL0"]["share"]
    ref = next((r["collection"]["weights"] for r in lad if r.get("rung") == "randL0" and "collection" in r), {})
    w = d["randL0"]["weights"]
    return {"status": "done", "n_tokens": tok["n_tokens"], "min_count": tok["min_count"],
            "shares": {k: {x: v[x] for x in ("share", "share_tokens_with_class_mean",
                                             "fraction_of_B_tokens_with_class_mean", "n_class_means")} for k, v in d.items()},
            "check_embR_ok": tok["check_ok"],
            "random_block0_share": s,
            "verdict": "one comparison" if s >= ONE else "two comparisons" if s <= TWO else "overlapping",
            "same_init_as_ladder": {k: (w.get(k) == ref.get(k) if ref else None) for k in ("embedding_sha256", "block0_sha256")},
            "transformers_version": [w.get("transformers_version"), ref.get("transformers_version")],
            "predictions": {"between .50 and .90 (.6)": TWO < s < ONE, "at least .90 (.3)": s >= ONE}}


def fmt(x, n=3):
    return "  -  " if x is None else f"{x:.{n}f}"


def report(out):
    p1, p2, p3 = out["part1"], out["part2"], out["part3"]
    print("Part 1, layer 13. Real F(k): " + ", ".join(f"k={k} {v:.3f}" for k, v in p1["F_real"].items()))
    print("  setting        rho   F(8)  F(16)  F(24)  F(40) |  D(8)   D(16)  D(24) | verdict       | minus real at k=40")
    for k, s in p1["settings"].items():
        F, D = s["F"], s.get("D", {})
        rho = s["rho"][K40][0] if s["rho"][K40] else None
        mr = s.get("minus_real_k40")
        print(f"  {k:13s} {fmt(rho, 2)}  " + "  ".join(fmt(F[x]) for x in KS + [K40]) + " | "
              + "  ".join("  -   " if x not in D else f"{D[x]:+.3f}" for x in KS) + f" | {s['verdict']:13s} | "
              + (" / ".join(f"{mr[w]:.3f}" for w in BULK) if mr else "-"))
    for name in ("remainder_N_minus_R", "gap_Z_minus_R"):
        x = p1[name]
        r = x["range_over_fitting"]
        print(f"  {name}: fitting settings {x['settings_that_fit']}; range "
              + ("none" if not r else " / ".join(f"{r[w][0]:.3f}-{r[w][1]:.3f}" for w in BULK))
              + "; over all settings " + " / ".join(f"{v[0]:.3f}-{v[1]:.3f}" for v in x["range_over_all"].values())
              + ("" if x["complete"] else "  (INCOMPLETE)"))
    print("  predictions:", p1["predictions"])
    print(f"Part 2, layer 0. R {' / '.join(fmt(p2['R'][w]) for w in BULK)}, N {' / '.join(fmt(p2['N'][w]) for w in BULK)}; "
          f"brackets at or below {' / '.join(fmt(p2['thresholds'][w]['brackets']) for w in BULK)}, reduces at or below "
          f"{' / '.join(fmt(p2['thresholds'][w]['reduces']) for w in BULK)}")
    for k, s in list(p2["dictionaries"].items()) + [("embR w=0.4", p2["embR"])]:
        if s.get("status") != "run":
            print(f"  {k}: {s.get('status')}")
            continue
        print(f"  {k}: seeds {s['seeds']}, rho {s['rho']}, FVU {[round(x, 3) for x in s['fvu']]} (target {s['fvu_target']}), "
              f"live {s['n_live']}; C all windows {' / '.join(fmt(s['C'][w]) for w in WINDOWS)}; atoms "
              f"{' / '.join(fmt(s['atoms']['gamma'][w]) for w in WINDOWS)}; " + (f"class {s['class']}; " if "class" in s else "")
              + f"SAE Spearman(power, rq) {fmt(s['sae_spearman_power_rq'])}, top-1% share {fmt(s['sae_top1pct_power_share'])}"
              + (f"; R {' / '.join(fmt(s['R'][w]) for w in WINDOWS)}, N {' / '.join(fmt(s['N'][w]) for w in WINDOWS)}" if "R" in s else ""))
    print(f"  verdict (w = 0.4): {p2['verdict']}")
    print("  predictions:", p2["predictions"])
    print("Part 3.", p3 if p3["status"] != "done" else
          {k: p3[k] for k in ("shares", "check_embR_ok", "verdict", "same_init_as_ladder", "predictions")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(ROOT / "results" / "r2_cpl"))
    a = ap.parse_args()
    D = Path(a.dir)
    cpl = dedup(rows(D / "runs_couple.jsonl"))
    real, sp2, rob = rows(R2 / "runs_real.jsonl"), rows(R2 / "runs_sparse2.jsonl"), rows(R2 / "runs_robust.jsonl")
    pm1, pm2, lad = rows(R2 / "runs_pmatch.jsonl"), rows(PM2 / "runs_pmatch2.jsonl"), rows(R2 / "runs_ladder.jsonl")
    cal = json.load(open(D / "couple_calibration.json")) if (D / "couple_calibration.json").exists() else {}
    tok = json.load(open(D / "token_identity.json")) if (D / "token_identity.json").exists() else None
    status = json.load(open(D / "couple_status.json")) if (D / "couple_status.json").exists() else None
    out = {"sources": {"couple": str(D / "runs_couple.jsonl"), "n_rows": len(cpl)},
           "job_code_sha256": sorted({r["job_code_sha256"] for r in cpl}), "status": status,
           "part1": part1(cpl, real, sp2, rob, pm1, pm2), "part2": part2(cpl, real, pm1, pm2, lad, cal),
           "part3": part3(tok, lad)}
    (D / "couple_summary.json").write_text(json.dumps(out, indent=1, default=float))
    report(out)
    print("wrote", D / "couple_summary.json")


if __name__ == "__main__":
    main()
