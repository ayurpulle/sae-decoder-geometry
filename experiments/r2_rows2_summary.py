"""Apply the rule of notes/prereg_rare_rows_layers.md to the decoder rows kept by r2_job_rows2.py, and put the six
layers beside layers 13 and 0 from r2_job_rows.py (CPU, a few minutes).

Per layer, by r2_rows_summary.py (unchanged: same pools, thresholds, 4,096 rows and scoring code): gamma of the real
and equal-power SAEs for the pools ALL, FIRING and BODY, the gap Z - R in each, and the three-way verdict for the gap
with the rare latents left out (ACCOUNT at half or less in both bulk windows, DO NOT at 80% or more in both, PARTLY
otherwise). Then, over all layers that have a result (with results/r2_rows/rows_summary.json for layers 13 and 0 when
it is present): at how many layers the real decoder is flatter than the equal-power null's by at least 0.05 in a bulk
window when the rare latents are left out.

  python experiments/r2_rows2_summary.py [--dir results/r2_rows2]
Writes <dir>/rows_summary.json and .txt (as r2_rows_summary.py) and <dir>/rows2_layers.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import r2_rows_summary as rs  # noqa: E402

MIN_GAP = 0.05
# stored seed-0 values, ranks 31-450 / 101-1000 (runs_real.jsonl step Q1 and runs_sparse2.jsonl)
rs.STORED.update({("R", 3): (0.6351, 0.7206), ("Z", 3): (0.9266, 1.0450), ("R", 6): (0.6924, 0.7850),
                  ("Z", 6): (0.9245, 1.0547), ("R", 9): (0.6366, 0.8138), ("Z", 9): (0.9302, 1.1012),
                  ("R", 17): (0.5244, 0.7496), ("Z", 17): (0.8788, 1.1166), ("R", 21): (0.4495, 0.6499),
                  ("Z", 21): (0.9481, 1.1008), ("R", 24): (0.4079, 0.6615), ("Z", 24): (0.9557, 1.1250)})


def main():
    rs.main()
    out = Path(sys.argv[sys.argv.index("--dir") + 1]) if "--dir" in sys.argv else ROOT / "results" / "r2_rows2"
    res = json.loads((out / "rows_summary.json").read_text())
    layers = {int(k): v for k, v in res["layers"].items()}
    first = ROOT / "results" / "r2_rows" / "rows_summary.json"
    if first.exists() and "--smoke" not in sys.argv:
        for k, v in json.loads(first.read_text())["layers"].items():
            layers.setdefault(int(k), v)
    rows = {}
    for L in sorted(layers):
        v = layers[L]
        gap = v.get("gap") or {}
        if "ALL" not in gap or "FIRING" not in gap:
            continue
        ver = (v.get("verdicts") or {}).get("gap|FIRING") or {}
        rows[L] = {"gap_all": gap["ALL"], "gap_firing": gap["FIRING"], "gap_body": gap.get("BODY"),
                   "verdict": ver.get("verdict"), "ratio": ver.get("ratio"),
                   "flatter_firing": [bool(x >= MIN_GAP) for x in gap["FIRING"]],
                   "source": "r2_rows2" if str(L) in res["layers"] else "r2_rows"}
    n = len(rows)
    count = {"ranks_31_450": sum(r["flatter_firing"][0] for r in rows.values()),
             "ranks_101_1000": sum(r["flatter_firing"][1] for r in rows.values()),
             "both": sum(all(r["flatter_firing"]) for r in rows.values()), "layers": n}
    (out / "rows2_layers.json").write_text(json.dumps({"min_gap": MIN_GAP, "layers": rows, "count": count}, indent=1))
    lines = ["", "Equal-power gap by layer, 4,096 rows (ranks 31-450 / 101-1000): all live | rare left out | verdict"]
    for L, r in rows.items():
        ratio = "n/a" if not r["ratio"] else " / ".join("n/a" if x is None else f"{x:.2f}" for x in r["ratio"])
        lines.append(f"  layer {L:>2}: {r['gap_all'][0]:+.3f} / {r['gap_all'][1]:+.3f} | {r['gap_firing'][0]:+.3f} / "
                     f"{r['gap_firing'][1]:+.3f} | {r['verdict'] or 'no verdict'} (left: {ratio}) [{r['source']}]")
    lines.append(f"Real flatter by at least {MIN_GAP} with rare latents left out: ranks 31-450 at {count['ranks_31_450']} "
                 f"of {n} layers, ranks 101-1000 at {count['ranks_101_1000']} of {n}, both windows at {count['both']} of {n}")
    print("\n".join(lines), flush=True)
    with open(out / "rows_summary.txt", "a") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
