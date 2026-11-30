"""How the number of rows changes the measured bulk gamma of a finite cloud (descriptive; chosen after the rescoring
runs were seen). Same simulation model as experiments/review4_live_count.py: a unit-normalised Gaussian cloud with
covariance Sigma^g, n points, gamma = its slope in a rank window divided by Sigma's slope there. Here Sigma is the saved
layer-0 (and layer-13) training covariance, n is 4,096 and 8,192 (the two row counts the rescoring runs use), and the
windows are the two bulk windows.

  python experiments/row_count_bias.py      -> results/r2_rows3/row_count_bias.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from geometry import slope_from_eigenvalues  # noqa: E402
import review4_live_count as lc  # noqa: E402

OUT = ROOT / "results" / "r2_rows3" / "row_count_bias.json"
BULK = [(30, 450), (100, 1000)]
GS = [0.25, 0.5, 0.75, 1.0]
NS = [4096, 8192]
DRAWS = 4


def main():
    res = {}
    for layer in (0, 13):
        cov = np.load(ROOT / "results" / "r2" / "sigma" / f"gemma-2-2b_L{layer}.npz")["cov"]
        lam = np.sort(np.linalg.eigvalsh(cov))[::-1]
        lam = np.clip(lam / lam[0], 1e-300, None)
        sig_sl = {str(w): slope_from_eigenvalues(lam, w)["slope"] for w in lc.WINDOWS}
        rng = np.random.default_rng(0)
        res[f"L{layer}"] = {}
        print(f"layer {layer}: measured gamma in ranks 31-450 / 101-1000 (mean over {DRAWS} draws)")
        for g in GS:
            row = {}
            for n in NS:
                ms = [lc.measured(lam, sig_sl, g, n, rng) for _ in range(DRAWS)]
                row[str(n)] = {str(w): [float(np.mean([m[str(w)] for m in ms])), float(np.std([m[str(w)] for m in ms], ddof=1))]
                               for w in BULK}
            res[f"L{layer}"][str(g)] = row
            a, b = row["4096"], row["8192"]
            print(f"  true {g:<4}: n 8,192 {b[str(BULK[0])][0]:.3f} / {b[str(BULK[1])][0]:.3f}; n 4,096 "
                  f"{a[str(BULK[0])][0]:.3f} / {a[str(BULK[1])][0]:.3f}; change "
                  f"{a[str(BULK[0])][0] - b[str(BULK[0])][0]:+.3f} / {a[str(BULK[1])][0] - b[str(BULK[1])][0]:+.3f}"
                  f"   (draw sd at most {max(max(v[1] for v in a.values()), max(v[1] for v in b.values())):.3f})")
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
