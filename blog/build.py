"""Collect the numbers behind the blog post's figures from the stored results and write them
into blog/index.html, between the <script id="post-data"> tags. Nothing is recomputed from
activations; every value is read from a result file that the paper's own figures use.

usage (from the repository root):  python blog/build.py          # refresh the data block
                                   python blog/build.py --print  # only print a summary
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from geometry import slope_from_eigenvalues  # noqa: E402

RES = ROOT / "results"
PRIMARY = (10, 150)  # ranks 11-150, zero-based start
BULK = [2, 3]  # positions of ranks 31-450 and 101-1000 in every stored gamma list


def load(rel):
    with open(RES / rel) as f:
        return json.load(f)


def r3(x):
    return round(float(x), 3)


# ---------------------------------------------------------------- Figure 1: 28 Gemma Scope SAEs at layer 12
def l0_figure():
    g = load("test1/gamma_l0_L12.json")
    sigma_slope = load("test1/sigma_1m_compare.json")["sigma_slope"]["1m"][str(PRIMARY)][12]
    ranks = np.unique(np.round(np.logspace(0, np.log10(2000), 56)).astype(int))
    saes = []
    for r in g["rows"]:
        nom = r["sae_id"].split("average_l0_")[1]
        eig = np.load(RES / "phase1" / f"eig_layer_12__width_{r['width']}__average_l0_{nom}.npy")
        fit = slope_from_eigenvalues(eig, PRIMARY)
        lr, le = np.log10(np.arange(1, len(eig) + 1)), np.log10(eig)
        b, a = np.polyfit(lr[PRIMARY[0]:PRIMARY[1]], le[PRIMARY[0]:PRIMARY[1]], 1)
        assert abs(b - fit["slope"]) < 1e-6, (b, fit["slope"])
        norm = le - le[0]  # log10 of eigenvalue relative to the largest one
        saes.append({
            "width": r["width"], "l0": round(float(r["l0"]), 1), "slope": r3(b),
            "icpt": r3(a - le[0]), "spec": [round(float(norm[k - 1]), 3) for k in ranks],
        })
    saes.sort(key=lambda s: s["l0"])
    li = [s for s in saes if s["width"] == "65k" and 60 < s["l0"] < 90]
    assert len(li) == 1
    li[0]["li"] = True
    x, y = np.log2([s["l0"] for s in saes]), np.array([s["slope"] for s in saes])
    b, a = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - a - b * x) ** 2) / np.sum((y - y.mean()) ** 2)
    return {"saes": saes, "ranks": [int(k) for k in ranks], "sigma_slope": r3(sigma_slope),
            "fit": {"a": r3(a), "b": r3(b), "r2": r3(r2)}}


# ---------------------------------------------------------------- Figures 4-6: scores with and without rare latents
def pools(s):
    p = s["pools"]
    # four decimals, so that a difference of two scores rounds the way the paper's tables do
    out = {"all": [round(float(p["ALL"]["gamma"][i]), 4) for i in BULK],
           "fir": [round(float(p["FIRING"]["gamma"][i]), 4) for i in BULK]}
    out["rare"] = round(1 - p["FIRING"]["n_pool"] / p["ALL"]["n_pool"], 3)
    return out


def rows_figures():
    first, second, third = load("r2_rows/rows_summary.json"), load("r2_rows2/rows_summary.json"), \
        load("r2_rows3/rows3_summary.json")
    by_layer = {}
    for d in (first, second):
        for s in d["saes"].values():
            if s["kind"] in ("R", "Z", "N"):
                by_layer.setdefault(s["layer"], {})[s["kind"]] = pools(s)
    layers = [{"layer": k, "R": v["R"], "Z": v["Z"]} for k, v in sorted(by_layer.items())]
    assert [d["layer"] for d in layers] == [0, 3, 6, 9, 13, 17, 21, 24]
    matched = [{"layer": k, **by_layer[k]} for k in (0, 13)]
    lad = {}
    for name, s in third["saes"].items():
        for key in ("embT", "embR", "rand"):
            if name.startswith(f"ladder-{key}") and s["kind"] in ("R", "Z", "N"):
                lad.setdefault(key, {})[s["kind"]] = pools(s)
    ladder = [
        {"key": "embT", "trained": True, "pair": "emb", **lad["embT"]},
        {"key": "embR", "trained": False, "pair": "emb", **lad["embR"]},
        {"key": "L0", "trained": True, "pair": "blk", **by_layer[0]},
        {"key": "randL0", "trained": False, "pair": "blk", **lad["rand"]},
    ]
    return layers, matched, ladder


def main():
    layers, matched, ladder = rows_figures()
    data = {"l0": l0_figure(), "layers": layers, "matched": matched, "ladder": ladder}
    f = data["l0"]
    lo, hi, li = f["saes"][0], f["saes"][-1], [s for s in f["saes"] if s.get("li")][0]
    print(f"28 SAEs: slope = {f['fit']['a']} + {f['fit']['b']} * log2(L0), R2 = {f['fit']['r2']}; "
          f"L0 {lo['l0']} -> {lo['slope']}, L0 {hi['l0']} -> {hi['slope']}; "
          f"published SAE: L0 {li['l0']}, slope {li['slope']}; Sigma slope {f['sigma_slope']}")
    for d in layers:
        gap = [[round(d["Z"][k][i] - d["R"][k][i], 2) for i in (0, 1)] for k in ("all", "fir")]
        print(f"layer {d['layer']:2d}: gap all {gap[0]}  without rare {gap[1]}  "
              f"rare share real {d['R']['rare']:.1%} null {d['Z']['rare']:.1%}")
    for d in matched + ladder:
        rem = [[round(d["N"][k][i] - d["R"][k][i], 2) for i in (0, 1)] for k in ("all", "fir")]
        print(f"{str(d.get('layer', d.get('key'))):>7}: remainder all {rem[0]}  without rare {rem[1]}")
    if "--print" in sys.argv:
        return
    page = ROOT / "blog" / "index.html"
    html = page.read_text(encoding="utf8")
    block = json.dumps(data, separators=(",", ":"))
    new, n = re.subn(r'(<script id="post-data" type="application/json">)[\s\S]*?(</script>)',
                     lambda m: m.group(1) + block + m.group(2), html)
    assert n == 1, "data block not found in blog/index.html"
    page.write_text(new, encoding="utf8")
    print(f"wrote {len(block):,} characters of data into {page.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
