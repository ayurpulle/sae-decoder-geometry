"""Round-2 GPU job 12 ("rows3"): the decoder rows of the ladder's SAEs and of the coupled null's SAE at layer 0, so that
the remainder without a trained model, and the coupled null, can be scored with the rarely firing latents left out.
Rule and predictions: notes/prereg_rare_rows_ladder.md (final before any run of this file; the note carries this file's
sha256). r2_job_ladder.py, r2_job_couple.py, r2_job_pmatch.py, r2_job_robust.py and r2_job_rows.py are imported and
not changed.

SAEs (TopK, width 16,384, k = 40, SAE seed 0, the stored configurations; decoder and encoder kept):
  n_<d>, z_<d>   power-matched and equal-power nulls (8,192 atoms, 16 active) of the datasets d = embR, randL0, embT at
                 their calibrated rho (.12, .40, .05), generated from the saved Sigma of the dataset. The power-matched
                 dictionary is rebuilt by r2_job_ladder.ensure_dict from the stored power file of the real seed-0 SAE
                 and compared with the stored report.
  r_<d>          real SAEs: 10M tokens of the dataset collected again by r2_job_ladder.py --collect (one dataset at a
                 time, in a background process while the nulls train), trained with r2_job_ladder.cli_real. The weights
                 the dataset was made from (embedding, and block 0 of the random model) are compared by hash with
                 those of the stored run, and the new covariance with the saved Sigma.
  c0             the coupled null at layer 0 (w = 0.4, rho .13), dictionary rebuilt by r2_job_couple.coupled_dict.
                 Run last; a failure here leaves the ladder steps as they are.
randL13 is not rerun (the paper treats that comparison as uninformative). Trained layer 0 is in results/r2_rows.

For every SAE, on 1M tokens (nulls: fresh generator tokens, stream 9,500,000; real: the last 1M cached tokens): firing
rate, power and Rayleigh quotient of each latent. Kept under results/r2_rows3/, in the layout of r2_job_rows.py:
wdec/<run>.npy, latents/<run>.npz, dicts/<tag>.npz, the standard score of every SAE in rows/ and runs_rows3.jsonl,
ladder_pmatch/ and coupled/ dictionary reports, rows_status.json. The rule is applied by
experiments/r2_rows3_summary.py, which the job runs at its end and which is rerun locally with results/r2_rows present.

Order: n_embR, n_randL0, n_embT, z_embR, z_randL0, z_embT, with a real SAE trained as soon as its tokens are on disk,
then c0. No SAE starts later than --budget_min minutes into the job (default 150).

  bash gpu/run_job.sh experiments/r2_job_rows3.py 3 20      (pod, HF_TOKEN set for google/gemma-2-2b)
  python experiments/r2_job_rows3.py --smoke                 (laptop: every step at toy scale, no download)
"""
import argparse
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
import r2_job_ladder as lad  # noqa: E402
import r2_job_pmatch as pm  # noqa: E402
import r2_job_robust as rb  # noqa: E402
import r2_job_rows as rw  # noqa: E402
from r2_common import log, py  # noqa: E402

JOB = "rows3"
OUT = ROOT / "results" / "r2_rows3"
GROUP, DICT_DIR = "saes_rows3", ROOT / "cache" / "rows3_dicts"
BUDGET_MIN = 150.0
SMOKE = False
LADDER = ["embR", "randL0", "embT"]  # the two datasets without trained weights first
RHO = {"embT": 0.05, "embR": 0.12, "randL0": 0.40}  # results/r2/ladder_calibration.json, V0 and V1 alike
TARGET = {"embT": 0.04421, "embR": 0.08490, "randL0": 0.29544}  # mean eval FVU of the three real SAEs (same file)
SIG_MODEL = {"embT": "ladder-embT-sig", "embR": "ladder-embR-sig", "randL0": "ladder-rand-sig"}  # stats-only dirs
# sha256 of the weights each dataset was collected from in the stored run (results/r2/runs_ladder.jsonl, "collection")
WEIGHTS = {"embT": {"embedding_sha256": "213e06a3c6f009065fe6cf8952e80b67659496e15fabefe3febaa4b6f7302dd9"},
           "embR": {"embedding_sha256": "b554b15e2a33fb108457de83ab4298f1da63205060d2570139951721b7d2eb7d"},
           "randL0": {"embedding_sha256": "aee71c96848cc61fc7e2d7bd4119885ad3321539e67d3d95a667cc0c6b450bbb",
                      "block0_sha256": "351dcc23adfad1a438a2241d40bfe85d2847420bacedb85bd23405b2290ecb6f"}}
CPL_DS, CPL_W, CPL_RHO = "L0", 0.4, 0.13  # the coupled null of r2_job_couple.py step c04 at its accepted rho
PER_SET_GB, MARGIN_GB = 46.1, 30.0
STATUS = rw.STATUS  # r2_job_rows.keep and save_status write this dictionary
STATUS.update({"weights": {}, "sigma_check": {}, "dictionaries": {}})


def note(msg):
    rw.note(msg)


def configure(smoke):
    """Point the imported jobs at this job's name and directories; --smoke shrinks every step."""
    global SMOKE, OUT, GROUP, DICT_DIR
    jc.DATA.pop("L13", None)
    if smoke:
        SMOKE = True
        OUT, DICT_DIR, GROUP = ROOT / "cache" / "rows3_smoke_out", ROOT / "cache" / "rows3_smoke_dicts", "rows3_smoke"
        jc.configure(True)  # r2_job_pmatch's toy scale, r2_job_couple's toy sizes and stand-in dataset names
        lad.smoke_config()
    for name in LADDER:  # the ladder datasets as r2_job_couple datasets: saved Sigma, calibrated target, real power file
        jc.DATA[name] = {"model": f"rows3-smoke-{name}" if smoke else SIG_MODEL[name], "layer": 0,
                         "label": lad.label(name), "target": TARGET[name],
                         "real": lad.run_dir(lad.cli_real(name, lad.K, 0)).name}
    jc.JOB, jc.OUT, jc.GROUP, jc.DICT_DIR, jc.BUDGET_MIN = JOB, OUT, GROUP, DICT_DIR, BUDGET_MIN
    if not smoke:
        jc.configure(False)  # copies the real SAEs' stored power files (the dictionary targets) into OUT/power
    pm.JOB, pm.OUT, pm.DICT_DIR = JOB, OUT, DICT_DIR
    lad.JOB, lad.OUT, lad.GROUP, lad.DICT_DIR, lad.BUDGET_MIN = JOB, OUT, GROUP + "_real", DICT_DIR, BUDGET_MIN
    rw.JOB, rw.OUT, rw.GROUP, rw.DICT_DIR, rw.BUDGET_MIN, rw.SMOKE = JOB, OUT, GROUP, DICT_DIR, BUDGET_MIN, SMOKE
    for d in ("power", "wdec", "latents", "dicts", "ladder_pmatch", "coupled"):
        (OUT / d).mkdir(parents=True, exist_ok=True)


def sigma(ds):
    """Sigma a dataset's nulls are generated from and all its SAEs are scored against: the saved training Sigma
    (r2_job_couple.sigma). The smoke run has no saved Sigma of a ladder dataset, so its toy collection stands in."""
    if SMOKE and ds in LADDER and ds not in jc._SIG:
        src = lad.act_dir(ds) / "stats.npz"
        assert src.exists(), f"smoke: {ds} is not collected yet"
        d = ROOT / "cache" / "acts" / jc.DATA[ds]["model"] / jc.hook(ds)
        d.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, d / "stats.npz")
        json.dump({"source": str(src), "note": "smoke: stats of the toy collection"}, open(d / "config.json", "w"))
        jc._SIG[ds] = rc.Sigma(d / "stats.npz", jc.DATA[ds]["label"], OUT)
    return jc.sigma(ds)


def kept(rd):
    return (OUT / "wdec" / f"{rd.name}.npy").exists() and (OUT / "latents" / f"{rd.name}.npz").exists()


# ------------------------------------------------------------------------------------------------ dictionaries ---
def ladder_dict(name):
    """The power-matched dictionary of a ladder dataset, rebuilt by r2_job_ladder.ensure_dict from the stored power
    file and the saved Sigma; its report is compared with the stored one. Returns (path, tag, row meta)."""
    t = lad.dict_tag(name)
    jc.real_power(name)  # smoke: writes the stand-in power file ensure_dict reads
    dpath = lad.ensure_dict(name, sigma(name))
    rep = json.loads((OUT / "ladder_pmatch" / f"{t}.json").read_text())
    dic = {"kind": "V1", "tag": t, "iterations": rep.get("iterations"), "converged": rep.get("converged"),
           "dict_file_sha256": rep.get("dict_file_sha256"), "atom_cloud_gamma_fixed": rep.get("atom_cloud_gamma_fixed"),
           "real_power_file_sha256": rep.get("real_power_file_sha256"), "stored_report": None}
    ref = jc.SRC / "ladder_pmatch" / f"{t}.json"
    if not SMOKE and ref.exists():
        r = json.loads(ref.read_text())
        g = max(abs(rep["atom_cloud_gamma_fixed"][w] - r["atom_cloud_gamma_fixed"][w]) for w in jc.WIN)
        dic["stored_report"] = {"file": jc.rel(ref), "iterations": r["iterations"], "atom_cloud_gamma_max_abs_diff": g,
                                "same_power_file": r.get("real_power_file_sha256") == rep.get("real_power_file_sha256")}
        if t not in STATUS["dictionaries"]:
            note(f"{t}: rebuilt in {rep['iterations']} rounds (stored {r['iterations']}), atom-cloud gamma differs from "
                 f"the stored report by at most {g:.2e}")
    STATUS["dictionaries"][t] = dic
    dst = OUT / "dicts" / f"{t}.npz"
    if not dst.exists():
        shutil.copy2(dpath, dst)
    return dpath, t, dic


def coupled_dict():
    out = jc.coupled_dict(CPL_DS, CPL_W)
    if out is None:
        raise RuntimeError("the rebuilt coupled dictionary does not agree with the pre-check; no SAE is trained on it")
    dpath, t, dic = out
    STATUS["dictionaries"][t] = {"kind": "coupled", "tag": t, "iterations": dic.get("iterations"),
                                 "max_abs_diff_from_precheck": dic.get("max_abs_diff_from_precheck"),
                                 "dict_file_sha256": dic.get("dict_file_sha256")}
    dst = OUT / "dicts" / f"{t}.npz"
    if not dst.exists():
        shutil.copy2(dpath, dst)
    return dpath, t, dic


# ----------------------------------------------------------------------------------------------------- SAEs ---
def null_sae(scorer, ds, null, rho, dpath, t, dic, M, L):
    """A null with a dictionary file (power-matched or coupled): train with the encoder kept, measure the latents on 1M
    fresh generator tokens, keep the rows, score the usual way (as r2_job_rows.null_sae does for its nulls)."""
    fvu, rd = jc.train(jc.cli(ds, jc.K40, M, L, rho, 0, dpath, t, save=True))
    sig = sigma(ds)
    if not kept(rd):
        scale = json.load(open(rd / "train.json"))["input_scale"]
        pw = rb.power_pass(rd, pm.null_batches(sig, M, L, 0, rho, dpath, scale))
        rw.keep(rd, pw, sig, {"data": ds, "null": null, "rho": rho, "fvu_eval": fvu, "step": null})
        del pw
    jc.submit(scorer, rd, sig, jc.meta(ds, null, "rows3", null, M, L, rho, dic,
                                       matched=bool(abs(fvu - jc.DATA[ds]["target"]) <= pm.TOL)))


def step_n(scorer, name):
    dpath, t, dic = ladder_dict(name)
    null_sae(scorer, name, "N", RHO[name], dpath, t, dic, lad.SP_M, lad.SP_L)


def step_z(scorer, name):
    sigma(name)
    rw.null_sae(scorer, name, "Z", RHO[name], "Z")  # the equal-power null needs no dictionary file


def step_c(scorer):
    dpath, t, dic = coupled_dict()
    null_sae(scorer, CPL_DS, "C", CPL_RHO, dpath, t, dic, jc.M_REF, jc.L_REF)


def check_collection(name):
    """Weight hashes of the new collection against the stored run's, and its covariance against the saved Sigma."""
    cfg = json.load(open(lad.act_dir(name) / "config.json"))
    w = cfg.get("weights", {})
    want = {} if SMOKE else WEIGHTS[name]
    same = all(w.get(k) == v for k, v in want.items())
    STATUS["weights"][name] = {"match": bool(same), "expected": want, "got": {k: w.get(k) for k in want},
                               "transformers_version": w.get("transformers_version"),
                               "torch_version": w.get("torch_version")}
    if not same:
        note(f"{name}: WEIGHTS DIFFER from the stored run's ({ {k: w.get(k) for k in want} })")
    cov, ref = np.load(lad.act_dir(name) / "stats.npz")["cov"], sigma(name).cov
    rel = float(np.linalg.norm(cov - ref) / np.linalg.norm(ref))
    STATUS["sigma_check"][name] = {"rel_frobenius_from_saved_sigma": rel}
    log(f"{name}: weights {'match' if same else 'DIFFER FROM'} the stored run's; new covariance differs from the saved "
        f"Sigma by a relative {rel:.2e}")
    rw.save_status()
    return cfg


def real_sae(scorer, name):
    """The real seed-0 SAE of a ladder dataset on the recollected tokens: train with the encoder kept, measure the
    latents on the last 1M cached tokens, keep the rows, score against the saved Sigma, delete the tokens."""
    cfg = check_collection(name)
    fvu, rd = lad.train(lad.cli_real(name, lad.K, 0, save=True))
    sig = sigma(name)
    if not kept(rd):
        scale = json.load(open(rd / "train.json"))["input_scale"]
        pw = rb.power_pass(rd, lad.acts_batches(name, scale))
        lad.empty_cache()
        rw.keep(rd, pw, sig, {"data": name, "null": "R", "fvu_eval": fvu, "step": "R"})
        del pw
    if not jc.done(rd.name):
        d = lad.DATASETS[name]
        m = {"part": "rows3", "step": "R", "null": "R", "cond": "real", "layer": d["layer"], "dataset": lad.label(name),
             "data": name, "whitened": False, "model": d["model"], "site": d["site"], "weights": d["weights"],
             "dataset_description": d["desc"], "job_code_sha256": rw.sha(__file__), "ladder_job_sha256": lad.job_sha(),
             "collection": cfg, "sigma_source": "saved training Sigma" if not SMOKE else "toy collection"}
        scorer.submit(jc.score_safe, rd, sig, m)
    lad.drop_acts(name)


class Collector:
    """Background collection of the ladder datasets (r2_job_ladder.py --collect), one dataset at a time."""

    def __init__(self, names):
        self.pending, self.proc, self.cur, self.fails = list(names), None, None, {}

    def ready(self):
        return [n for n in self.pending if (lad.act_dir(n) / "acts.npy").exists()]

    def poll(self):
        """Report a finished collection; start the next one when none runs and a pending dataset has no tokens."""
        if self.proc is not None and self.proc.poll() is not None:
            if self.proc.returncode != 0 or not (lad.act_dir(self.cur) / "acts.npy").exists():
                self.fails[self.cur] = self.fails.get(self.cur, 0) + 1
                note(f"collection of {self.cur} exited {self.proc.returncode} without tokens (attempt {self.fails[self.cur]})")
                if self.fails[self.cur] >= 2:
                    note(f"giving up on the real SAE of {self.cur}")
                    self.pending.remove(self.cur)
                    STATUS["steps"][f"r_{self.cur}"] = {"state": "failed", "error": "collection failed twice"}
            self.proc = None
        todo = [n for n in self.pending if n not in self.ready()]
        if self.proc is None and todo:
            free = rc.disk_free_gb(ROOT / "cache")
            if not SMOKE and free < PER_SET_GB + MARGIN_GB:
                if not self.ready():  # nothing on disk will be freed by a real SAE
                    note(f"not enough disk to collect {todo[0]} ({free:.0f} GB free)")
                    self.pending = []
                return
            self.cur = todo[0]
            logf = open(OUT / "rows_collect.log", "a")
            self.proc = subprocess.Popen([sys.executable, "-u", str(ROOT / "experiments" / "r2_job_ladder.py"),
                                          "--collect", self.cur, *(["--smoke"] if SMOKE else [])],
                                         cwd=ROOT, env=os.environ, stdout=logf, stderr=subprocess.STDOUT)
            log(f"collecting {self.cur} in the background (pid {self.proc.pid}, log rows_collect.log)")

    def wait(self):
        if self.proc is not None:
            log(f"waiting for the collection of {self.cur}")
            while self.proc.poll() is None:
                time.sleep(2 if SMOKE else 20)


def main():
    global BUDGET_MIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--budget_min", type=float, default=None, help="no SAE starts after this many minutes (default 150)")
    ap.add_argument("--datasets", nargs="*", default=None, choices=LADDER, help="subset of the ladder datasets")
    ap.add_argument("--no_real", action="store_true", help="skip the real SAEs (no model download)")
    ap.add_argument("--no_coupled", action="store_true", help="skip the coupled null at layer 0")
    a = ap.parse_args()
    if a.budget_min is not None:
        BUDGET_MIN = a.budget_min
    if not a.smoke:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # two processes share the card
    configure(a.smoke)
    (ROOT / "cache").mkdir(exist_ok=True)
    names = [n for n in LADDER if a.datasets is None or n in a.datasets]
    log(f"job {JOB}: git {rc.git_hash()}, job sha256 {rw.sha(__file__)[:12]}, ladder job {lad.job_sha()[:12]}, couple job "
        f"{jc.job_sha()[:12]}, rows job {rw.sha(rw.__file__)[:12]}, pmatch job {pm.job_sha()[:12]}, robust job "
        f"{rb.job_sha()[:12]}, generator {pm.gen_sha()[:12]}, out {OUT}, datasets {names}, "
        f"{rc.disk_free_gb(ROOT / 'cache'):.0f} GB free for the cache, budget {BUDGET_MIN:.0f} min")
    STATUS["job_code_sha256"] = rw.sha(__file__)
    rb.use_windows(rb.GEMMA_WINDOWS)
    scorer = rc.Scorer()
    reals = [] if a.no_real else list(names)
    if reals and not SMOKE and not rb.hf_access():
        note("no access to the model: real SAEs skipped")
        reals = []
    reals = [n for n in reals if not kept(lad.run_dir(lad.cli_real(n, lad.K, 0, save=True)))]
    col = Collector(reals)
    if SMOKE:  # the toy nulls are generated from the toy collections, so those come first
        for n in list(col.pending):
            col.poll()
            col.wait()
        col.poll()
    else:
        for n in names:  # Sigma of the nulls from the saved files, before anything else touches the cache
            sigma(n)
        col.poll()

    def run(name, fn):
        t0 = pm.minutes()
        log(f"step {name} ({t0:.0f} min into the job)")
        try:
            fn()
            state = {"state": "done"}
        except (jc.BudgetSpent, lad.BudgetSpent) as e:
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
        for n in [x for x in names if x in col.ready()]:
            if jc.can_start():
                run(f"r_{n}", lambda n=n: real_sae(scorer, n))
            else:
                STATUS["steps"][f"r_{n}"] = {"state": "budget", "note": "budget spent before the real SAE"}
                lad.drop_acts(n)
            col.pending.remove(n)
            col.poll()

    tasks = [(f"n_{n}", lambda n=n: step_n(scorer, n)) for n in names] + \
            [(f"z_{n}", lambda n=n: step_z(scorer, n)) for n in names]
    retry = []
    for task in tasks:
        if run(*task) == "failed" and col.proc is not None:
            retry.append(task)  # e.g. GPU memory while a collection runs: once more after it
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
    if a.no_coupled:
        STATUS["steps"]["c0"] = {"state": "skipped", "note": "--no_coupled"}
    elif jc.can_start():
        run("c0", lambda: step_c(scorer))
    else:
        STATUS["steps"]["c0"] = {"state": "budget", "note": "budget spent before the coupled null"}
    scorer.finish()
    rw.save_status()
    try:
        py(ROOT / "experiments" / "r2_rows3_summary.py", "--dir", OUT, *(["--smoke"] if SMOKE else []))
    except Exception as e:  # rerun locally after the pull; never fail the job on it
        log(f"r2_rows3_summary failed ({e}); rerun locally")
    failed = [n for n, s in STATUS["steps"].items() if s["state"] == "failed"]
    states = ", ".join(n + " " + s["state"] for n, s in STATUS["steps"].items())
    log(f"results {OUT}: {rc.du_gb(OUT):.2f} GB")
    log(f"JOB DONE rows3 ({pm.minutes():.0f} min; steps {states}; {len(jc.STATUS['score_errors'])} score errors)")
    sys.exit(1 if failed or jc.STATUS["score_errors"] else 0)


if __name__ == "__main__":
    main()
