"""Round-2 GPU job 10 ("rows"): retrain six stored SAEs and keep their decoder rows and per-latent firing rates, so
that gamma can be scored with the rarely firing latents left out. Rule and predictions: notes/prereg_rare_rows.md
(final before any run of this file; the note carries this file's sha256). r2_job_couple.py, r2_job_pmatch.py and
r2_job_robust.py are imported and not changed.

SAEs (TopK, width 16,384, k = 40, SAE seed 0, the stored configurations; decoder and encoder kept):
  n13, n0   power-matched null (V1 dictionary rebuilt by r2_job_pmatch.ensure_dict, 8,192 atoms, 16 active), layer 13
            at rho .43 and layer 0 at rho .13
  z13, z0   equal-power null, same setting and rho
  r13, r0   real Gemma-2-2B SAEs: 10M tokens of each layer collected again by r2_job_robust.collect_layers (in a
            background process while the nulls train) and trained by r2_job_robust.do_real
  z13r0     extra, only inside the budget: equal-power null at layer 13 with rho = 0
For every SAE, on 1M tokens (nulls: fresh generator tokens, stream 9,500,000; real: the last 1M cached tokens):
firing rate, power and Rayleigh quotient of each latent. Kept under results/r2_rows/:
  wdec/<run>.npy       decoder rows (float32)
  latents/<run>.npz    freq, pi, rayleigh, live (fired in the 1M sample), live_eval (fired on the evaluation split)
  dicts/<tag>.npz      the two rebuilt V1 dictionaries
  rows/, runs_rows.jsonl, dec/   the standard score of each null (n = 8,192, all live), as in the other jobs
  real/                r2_job_robust's rows and power files for the two real SAEs
The rule is applied by experiments/r2_rows_summary.py, which the job runs at its end and which can be rerun locally.

Order: n13, z13, r13, n0, z0, r0, z13r0, with a real SAE trained as soon as its tokens are on disk. No SAE starts
later than --budget_min minutes into the job (default 100).

  bash gpu/run_job.sh experiments/r2_job_rows.py 2.5 20     (pod, HF_TOKEN set for google/gemma-2-2b)
  python experiments/r2_job_rows.py --smoke                  (laptop: every step at toy scale, no download)
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import r2_common as rc  # noqa: E402
import r2_job_couple as jc  # noqa: E402
import r2_job_pmatch as pm  # noqa: E402
import r2_job_robust as rb  # noqa: E402
from r2_common import log, py  # noqa: E402

JOB = "rows"
OUT = ROOT / "results" / "r2_rows"
GROUP, DICT_DIR = "saes_rows", ROOT / "cache" / "rows_dicts"
BUDGET_MIN = 100.0
SMOKE = False
RHO = {"L13": 0.43, "L0": 0.13}
LAYERS = {"L13": 13, "L0": 0}
REAL_LAYERS = [13, 0]
PER_LAYER_GB, MARGIN_GB = 46.1, 40.0
REF_REPORT = {"L13": ROOT / "results" / "r2" / "pmatch" / "pmV1L13M8192ds0.json",
              "L0": ROOT / "results" / "r2" / "pmatch" / "pmV1L0M8192ds0.json"}
STATUS = {"steps": {}, "notes": [], "kept": []}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_status():
    jc.save_json(OUT / "rows_status.json", STATUS | {"score_errors": jc.STATUS["score_errors"],
                                                     "couple_notes": jc.STATUS["notes"]})


def note(msg):
    log(msg)
    STATUS["notes"].append(msg)
    save_status()


def configure(smoke):
    """Point the three imported jobs at this job's name and directories; --smoke shrinks everything."""
    global SMOKE, OUT, GROUP, DICT_DIR
    jc.DATA.pop("embR", None)
    if smoke:
        SMOKE = True
        OUT, DICT_DIR, GROUP = ROOT / "cache" / "rows_smoke_out", ROOT / "cache" / "rows_smoke_dicts", "rows_smoke"
        jc.configure(True)  # sets pm's toy scale and the stand-in dataset names
        rb.smoke_config()
        rb.P_LAYERS = list(REAL_LAYERS)
    jc.JOB, jc.OUT, jc.GROUP, jc.DICT_DIR, jc.BUDGET_MIN = JOB, OUT, GROUP, DICT_DIR, BUDGET_MIN
    if not smoke:
        jc.configure(False)  # copies the real SAEs' power files (the dictionary targets) into OUT/power
    pm.JOB, pm.OUT, pm.DICT_DIR = JOB, OUT, DICT_DIR
    rb.JOB, rb.OUT, rb.PGROUP = "rows_real", OUT / "real", GROUP + "_real"
    for d in ("power", "wdec", "latents", "dicts", "real"):
        (OUT / d).mkdir(parents=True, exist_ok=True)


def atomic_npy(path, arr):
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def atomic_npz(path, **arrays):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def keep(rd, pw, sig, info):
    """Decoder rows and per-latent arrays of one SAE from its power pass."""
    W = pw["W_dec"].astype(np.float64)
    norm = np.linalg.norm(W, axis=1)
    D = W / norm[:, None]
    n = pw["n"]
    rq = np.concatenate([((D[i:i + 4096] @ sig.cov) * D[i:i + 4096]).sum(1) for i in range(0, len(D), 4096)])
    rq /= np.trace(sig.cov) / D.shape[1]
    live_eval = np.load(rd / "fires.npy") > 0
    atomic_npy(OUT / "wdec" / f"{rd.name}.npy", pw["W_dec"].astype(np.float32))
    atomic_npz(OUT / "latents" / f"{rd.name}.npz", freq=pw["fires"] / n, pi=pw["s2"] / n * norm ** 2, rayleigh=rq,
               fires=pw["fires"], live=pw["fires"] > 0, live_eval=live_eval, n_tokens=n, power_fvu=pw["fvu"],
               dec_norm=norm)
    f = pw["fires"][live_eval] / n
    STATUS["kept"].append(info | {"run": rd.name, "n_live_eval": int(live_eval.sum()),
                                  "rare": int((f < 1e-4).sum()), "frequent": int((f > 1e-2).sum()),
                                  "power_fvu": float(pw["fvu"])})
    save_status()
    log(f"kept {rd.name}: {int(live_eval.sum())} live on the eval split, {int((f < 1e-4).sum())} rare, "
        f"{int((f > 1e-2).sum())} frequent, power-sample FVU {pw['fvu']:.3f}")


def v1(ds):
    """The V1 dictionary of this dataset, rebuilt; its atom cloud is compared with the stored report."""
    layer = LAYERS[ds]
    t = pm.tag("V1", layer, jc.M_REF, 0)
    jc.real_power(ds)  # smoke: writes the stand-in power file ensure_dict reads
    dpath = pm.ensure_dict("V1", layer, jc.M_REF, 0, jc.sigma(ds), jc.build_dev())
    assert dpath is not None, f"{t}: no real power file"
    rep = json.loads((OUT / "pmatch" / f"{t}.json").read_text())
    dic = {"kind": "V1", "tag": t, "iterations": rep.get("iterations"), "dict_file_sha256": rep.get("dict_file_sha256"),
           "atom_cloud_gamma_fixed": rep.get("atom_cloud_gamma_fixed"), "stored_report": None}
    ref = REF_REPORT[ds]
    if not SMOKE and ref.exists():
        r = json.loads(ref.read_text())
        g = max(abs(rep["atom_cloud_gamma_fixed"][w] - r["atom_cloud_gamma_fixed"][w]) for w in jc.WIN)
        dic["stored_report"] = {"file": jc.rel(ref), "iterations": r["iterations"], "atom_cloud_gamma_max_abs_diff": g}
        if "v1cmp_" + t not in STATUS:
            STATUS["v1cmp_" + t] = dic["stored_report"]
            note(f"{t}: rebuilt in {rep['iterations']} rounds (stored {r['iterations']}), atom-cloud gamma differs from "
                 f"the stored report by at most {g:.2e}")
    dst = OUT / "dicts" / f"{t}.npz"
    if not dst.exists():
        shutil.copy2(dpath, dst)
    return dpath, t, dic


def null_sae(scorer, ds, null, rho, step):
    """Train (decoder and encoder kept), measure the latents on 1M fresh tokens, keep the rows, score the usual way."""
    dpath, t, dic = v1(ds) if null == "N" else (None, None, None)
    fvu, rd = jc.train(jc.cli(ds, jc.K40, jc.M_REF, jc.L_REF, rho, 0, dpath, t, save=True))
    sig = jc.sigma(ds)
    if not (OUT / "latents" / f"{rd.name}.npz").exists() or not (OUT / "wdec" / f"{rd.name}.npy").exists():
        scale = json.load(open(rd / "train.json"))["input_scale"]
        pw = rb.power_pass(rd, pm.null_batches(sig, jc.M_REF, jc.L_REF, 0, rho, dpath, scale))
        keep(rd, pw, sig, {"data": ds, "null": null, "rho": rho, "fvu_eval": fvu, "step": step})
        del pw
    jc.submit(scorer, rd, sig, jc.meta(ds, null, "rows", step, jc.M_REF, jc.L_REF, rho, dic,
                                       matched=bool(abs(fvu - jc.DATA[ds]["target"]) <= pm.TOL)))


def real_sae(scorer, layer):
    """r2_job_robust.do_real (train with the encoder, power on the last 1M cached tokens, tokens deleted), then the
    rows and the per-latent arrays in this job's layout."""
    name = rb.p_real_name(layer)
    rd = ROOT / "cache" / rb.PGROUP / name
    if not (rb.OUT / "power" / f"{name}.npz").exists():
        rb.do_real(scorer, layer)
        scorer.finish()
    z = np.load(rb.OUT / "power" / f"{name}.npz")
    atomic_npy(OUT / "wdec" / f"{name}.npy", np.load(rd / "W_dec.npy").astype(np.float32))
    atomic_npz(OUT / "latents" / f"{name}.npz", **{k: z[k] for k in z.files})
    le, f = z["live_eval"], z["freq"]
    STATUS["kept"].append({"data": f"L{layer}", "null": "R", "run": name, "n_live_eval": int(le.sum()),
                           "rare": int((le & (f < 1e-4)).sum()), "frequent": int((le & (f > 1e-2)).sum()),
                           "fvu_eval": json.load(open(rd / "train.json"))["fvu_eval"]})
    save_status()
    log(f"kept {name}: {int(le.sum())} live on the eval split, {int((le & (f < 1e-4)).sum())} rare")


class Collector:
    """Background collection of the real tokens (r2_job_robust.py --collect), as many layers at once as the disk holds."""

    def __init__(self, layers):
        self.pending, self.proc, self.batch, self.fails = list(layers), None, [], 0

    def ready(self):
        return [L for L in self.pending if (rb.act_dir(rb.P_MODEL, L) / "acts.npy").exists()]

    def poll(self):
        """Start a collection when none runs and a pending layer has no tokens; report a finished one."""
        if self.proc is not None and self.proc.poll() is not None:
            missing = [L for L in self.batch if not (rb.act_dir(rb.P_MODEL, L) / "acts.npy").exists()]
            if self.proc.returncode != 0 or missing:
                self.fails += 1
                note(f"collection exited {self.proc.returncode}, layers without tokens {missing} (attempt {self.fails})")
                if self.fails >= 2:
                    note("giving up on the real SAEs that have no tokens")
                    self.pending = self.ready()
            self.proc = None
        todo = [L for L in self.pending if L not in self.ready()]
        if self.proc is None and todo:
            fit = len(todo) if SMOKE else int((rc.disk_free_gb(ROOT / "cache") - MARGIN_GB) // PER_LAYER_GB)
            if fit < 1:
                if not self.ready():
                    note(f"not enough disk to collect a layer ({rc.disk_free_gb(ROOT / 'cache'):.0f} GB free)")
                    self.pending = []
                return
            self.batch = todo[:fit]
            logf = open(OUT / "rows_collect.log", "a")
            self.proc = subprocess.Popen([sys.executable, "-u", str(ROOT / "experiments" / "r2_job_robust.py"),
                                          "--collect", *map(str, self.batch), *(["--smoke"] if SMOKE else [])],
                                         cwd=ROOT, env=os.environ, stdout=logf, stderr=subprocess.STDOUT)
            log(f"collecting layers {self.batch} in the background (pid {self.proc.pid}, log rows_collect.log)")

    def wait(self):
        if self.proc is not None:
            log("waiting for the collection")
            while self.proc.poll() is None:
                time.sleep(20)


def main():
    global BUDGET_MIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--budget_min", type=float, default=None, help="no SAE starts after this many minutes (default 100)")
    ap.add_argument("--no_real", action="store_true", help="skip the real SAEs (no model download)")
    a = ap.parse_args()
    if a.budget_min is not None:
        BUDGET_MIN = a.budget_min
    if not a.smoke:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # two processes share the card
    configure(a.smoke)
    log(f"job {JOB}: git {rc.git_hash()}, job sha256 {sha(__file__)[:12]}, couple job {jc.job_sha()[:12]}, pmatch job "
        f"{pm.job_sha()[:12]}, robust job {rb.job_sha()[:12]}, generator {pm.gen_sha()[:12]}, out {OUT}, "
        f"{rc.disk_free_gb(ROOT / 'cache') if (ROOT / 'cache').exists() else rc.disk_free_gb():.0f} GB free for the "
        f"cache, budget {BUDGET_MIN:.0f} min")
    STATUS["job_code_sha256"] = sha(__file__)
    (ROOT / "cache").mkdir(exist_ok=True)
    rb.use_windows(rb.GEMMA_WINDOWS)
    scorer = rc.Scorer()
    reals = [] if a.no_real else list(REAL_LAYERS)
    if reals and not SMOKE and not rb.hf_access():
        note("no access to the model: real SAEs skipped")
        reals = []
    reals = [L for L in reals if not (OUT / "wdec" / f"{rb.p_real_name(L)}.npy").exists()
             or not (OUT / "latents" / f"{rb.p_real_name(L)}.npz").exists()]
    for ds in LAYERS:  # Sigma of the nulls from the saved files, before anything else touches the cache
        jc.sigma(ds)
    col = Collector(reals)
    col.poll()
    tasks = [("n13", lambda: null_sae(scorer, "L13", "N", RHO["L13"], "N")),
             ("z13", lambda: null_sae(scorer, "L13", "Z", RHO["L13"], "Z")),
             ("n0", lambda: null_sae(scorer, "L0", "N", RHO["L0"], "N")),
             ("z0", lambda: null_sae(scorer, "L0", "Z", RHO["L0"], "Z"))]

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
        save_status()
        return state["state"]

    def reals_ready():
        col.poll()
        for L in col.ready():
            if jc.can_start():
                run(f"r{L}", lambda L=L: real_sae(scorer, L))
            else:
                STATUS["steps"][f"r{L}"] = {"state": "budget", "note": "budget spent before the real SAE"}
                rb.drop_acts(L)
            col.pending.remove(L)
            col.poll()

    retry = []
    for name, fn in tasks:
        if run(name, fn) == "failed" and col.proc is not None:
            retry.append((name, fn))  # e.g. GPU memory while the collection runs: once more after it
        reals_ready()
    if retry:
        col.wait()
        reals_ready()
        for name, fn in retry:
            run(name, fn)
    while col.pending:
        col.wait()
        before = list(col.pending)
        reals_ready()
        if col.pending == before and col.proc is None:
            break
    if jc.can_start():
        run("z13r0", lambda: null_sae(scorer, "L13", "Z", 0.0, "Z0"))
    else:
        STATUS["steps"]["z13r0"] = {"state": "budget", "note": "extra not started"}
    scorer.finish()
    save_status()
    try:
        py(ROOT / "experiments" / "r2_rows_summary.py", "--dir", OUT, *(["--smoke"] if SMOKE else []))
    except Exception as e:  # rerun locally after the pull; never fail the job on it
        log(f"r2_rows_summary failed ({e}); rerun locally")
    failed = [n for n, s in STATUS["steps"].items() if s["state"] == "failed"]
    states = ", ".join(n + " " + s["state"] for n, s in STATUS["steps"].items())
    log(f"results {OUT}: {rc.du_gb(OUT):.2f} GB")
    log(f"JOB DONE rows ({pm.minutes():.0f} min; steps {states}; {len(jc.STATUS['score_errors'])} score errors)")
    sys.exit(1 if failed or jc.STATUS["score_errors"] else 0)


if __name__ == "__main__":
    main()
