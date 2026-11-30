"""Round-2 GPU job 11 ("rows2"): the decoder rows of the real and equal-power SAEs at the six Gemma-2-2B layers that
r2_job_rows.py did not cover (3, 6, 9, 17, 21, 24), so that the equal-power gap can be scored at every layer with the
rarely firing latents left out. Rule and predictions: notes/prereg_rare_rows_layers.md (final before any run of this
file; the note carries this file's sha256). r2_job_rows.py and the jobs it imports are used unchanged.

SAEs (TopK, width 16,384, k = 40, SAE seed 0, the stored configurations; decoder and encoder kept), per layer:
  z<L>   equal-power null in the reference setting (8,192 atoms, 16 active) at the layer's calibrated rho
         (.25, .29, .34, .35, .32, .40 at layers 3, 6, 9, 17, 21, 24)
  r<L>   real SAE: 10M tokens of the layer collected again (r2_job_robust.collect_layers, in a background process
         while the nulls train) and trained by r2_job_robust.do_real
No power-matched null: none was ever trained at these layers. Per SAE, as in r2_job_rows.py: firing rate, power and
Rayleigh quotient of each latent on 1M tokens; wdec/<run>.npy, latents/<run>.npz; the standard score of each null in
rows/. Everything under results/r2_rows2/. The rule is applied by experiments/r2_rows2_summary.py.

Order of layers: 9, 17, 6, 21, 3, 24 (a budget cut leaves a spread over depth). A real SAE is trained as soon as its
tokens are on disk. No SAE starts later than --budget_min minutes into the job (default 170).

  bash gpu/run_job.sh experiments/r2_job_rows2.py 3.5 20     (pod, HF_TOKEN set for google/gemma-2-2b)
  python experiments/r2_job_rows2.py --smoke                  (laptop: every step at toy scale, no download)
"""
import argparse
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import r2_common as rc  # noqa: E402
import r2_job_couple as jc  # noqa: E402
import r2_job_pmatch as pm  # noqa: E402
import r2_job_robust as rb  # noqa: E402
import r2_job_rows as rw  # noqa: E402
from r2_common import log, py  # noqa: E402

JOB = "rows2"
ORDER = [9, 17, 6, 21, 3, 24]
RHO = {3: 0.25, 6: 0.29, 9: 0.34, 17: 0.35, 21: 0.32, 24: 0.40}  # sparse2_calibration.json (r2_job_robust.SP2_RHO)
TARGET = {3: 0.204, 6: 0.216, 9: 0.250, 17: 0.252, 21: 0.252, 24: 0.269}  # real FVU, three-seed mean
BUDGET_MIN = 170.0


def configure(smoke):
    """r2_job_rows.configure with this job's name, directories and datasets (no power-matched null, so no power files)."""
    rw.JOB, rw.OUT, rw.GROUP, rw.DICT_DIR = JOB, ROOT / "results" / "r2_rows2", "saes_rows2", ROOT / "cache" / "rows2_dicts"
    rw.BUDGET_MIN = BUDGET_MIN
    jc.DATA.clear()  # r2_job_couple.configure then checks no power file
    rw.configure(smoke)
    if smoke:  # r2_job_rows.configure(True) chose its own toy directories: move this job to others
        rw.OUT, rw.DICT_DIR, rw.GROUP = ROOT / "cache" / "rows2_smoke_out", ROOT / "cache" / "rows2_smoke_dicts", "rows2_smoke"
        jc.JOB, jc.OUT, jc.GROUP, jc.DICT_DIR = JOB, rw.OUT, rw.GROUP, rw.DICT_DIR
        pm.JOB, pm.OUT, pm.DICT_DIR = JOB, rw.OUT, rw.DICT_DIR
        rb.JOB, rb.OUT, rb.PGROUP = "rows2_real", rw.OUT / "real", rw.GROUP + "_real"
        for d in ("power", "wdec", "latents", "dicts", "real"):
            (rw.OUT / d).mkdir(parents=True, exist_ok=True)
    for L in ORDER:
        jc.DATA[f"L{L}"] = {"model": f"couple-smoke-L{L}" if smoke else "gemma-2-2b-sig", "layer": L,
                            "label": f"gemma-2-2b_L{L}", "target": TARGET[L],
                            "real": f"gemma-2-2b__blocks.{L}.hook_resid_post__real__w16384__k40__s0"}
        if not smoke:
            assert (jc.SRC / "sigma" / f"gemma-2-2b_L{L}.npz").exists(), f"saved Sigma of layer {L} missing"


def main():
    global BUDGET_MIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--budget_min", type=float, default=None, help="no SAE starts after this many minutes (default 170)")
    ap.add_argument("--layers", type=int, nargs="*", default=None, help="subset of 9 17 6 21 3 24, in that order")
    ap.add_argument("--no_real", action="store_true", help="skip the real SAEs (no model download)")
    a = ap.parse_args()
    if a.budget_min is not None:
        BUDGET_MIN = a.budget_min
    if not a.smoke:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # two processes share the card
    configure(a.smoke)
    layers = [L for L in ORDER if a.layers is None or L in a.layers]
    if a.smoke:
        layers = layers[:2]
    OUT, STATUS = rw.OUT, rw.STATUS
    (ROOT / "cache").mkdir(exist_ok=True)
    log(f"job {JOB}: git {rc.git_hash()}, job sha256 {rw.sha(__file__)[:12]}, rows job {rw.sha(rw.__file__)[:12]}, couple "
        f"job {jc.job_sha()[:12]}, pmatch job {pm.job_sha()[:12]}, robust job {rb.job_sha()[:12]}, out {OUT}, layers "
        f"{layers}, {rc.disk_free_gb(ROOT / 'cache'):.0f} GB free for the cache, budget {BUDGET_MIN:.0f} min")
    STATUS["job_code_sha256"] = rw.sha(__file__)
    rb.use_windows(rb.GEMMA_WINDOWS)
    scorer = rc.Scorer()
    reals = [] if a.no_real else list(layers)
    if reals and not a.smoke and not rb.hf_access():
        rw.note("no access to the model: real SAEs skipped")
        reals = []
    reals = [L for L in reals if not (OUT / "wdec" / f"{rb.p_real_name(L)}.npy").exists()
             or not (OUT / "latents" / f"{rb.p_real_name(L)}.npz").exists()]
    for L in layers:  # Sigma of the nulls from the saved files, before anything else touches the cache
        jc.sigma(f"L{L}")
    col = rw.Collector(reals)
    col.poll()

    def run(name, fn):
        t0 = pm.minutes()
        log(f"step {name} ({t0:.0f} min into the job)")
        try:
            fn()
            state = {"state": "done"}
        except jc.BudgetSpent as e:
            log(f"step {name}: {e}")
            state = {"state": "budget", "note": str(e)}
        except Exception as e:
            log(f"step {name} FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()}")
            state = {"state": "failed", "error": f"{type(e).__name__}: {e}"}
        STATUS["steps"][name] = state | {"start_min": t0, "end_min": pm.minutes()}
        rw.save_status()
        return state["state"]

    def reals_ready():
        col.poll()
        for L in [x for x in layers if x in col.ready()]:
            if jc.can_start():
                run(f"r{L}", lambda L=L: rw.real_sae(scorer, L))
            else:
                STATUS["steps"][f"r{L}"] = {"state": "budget", "note": "budget spent before the real SAE"}
                rb.drop_acts(L)
            col.pending.remove(L)
            col.poll()

    retry = []
    for L in layers:
        task = (f"z{L}", lambda L=L: rw.null_sae(scorer, f"L{L}", "Z", RHO[L], "Z"))
        if run(*task) == "failed" and col.proc is not None:
            retry.append(task)  # e.g. GPU memory while the collection runs: once more after it
        reals_ready()
    if retry:
        col.wait()
        reals_ready()
        for task in retry:
            run(*task)
    while col.pending:
        col.wait()
        before = list(col.pending)
        reals_ready()
        if col.pending == before and col.proc is None:
            break
    scorer.finish()
    rw.save_status()
    try:
        py(ROOT / "experiments" / "r2_rows2_summary.py", "--dir", OUT, *(["--smoke"] if a.smoke else []))
    except Exception as e:  # rerun locally after the pull; never fail the job on it
        log(f"r2_rows2_summary failed ({e}); rerun locally")
    failed = [n for n, s in STATUS["steps"].items() if s["state"] == "failed"]
    states = ", ".join(n + " " + s["state"] for n, s in STATUS["steps"].items())
    log(f"results {OUT}: {rc.du_gb(OUT):.2f} GB")
    log(f"JOB DONE rows2 ({pm.minutes():.0f} min; steps {states}; {len(jc.STATUS['score_errors'])} score errors)")
    sys.exit(1 if failed or jc.STATUS["score_errors"] else 0)


if __name__ == "__main__":
    main()
