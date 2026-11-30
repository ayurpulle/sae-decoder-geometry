"""Round-2 GPU job 9 ("couple"): reconstruction curves of the sparse nulls at small k, a power-matched null with power
tied to direction, and the token-identity share of a random model's first block. Rules and predictions:
notes/prereg_coupled_fvuk.md (final before any run of this file; the note carries this file's sha256 and every row
records it). r2_job_pmatch.py, r2_pmatch_gen.py, r2_job_ladder.py and coupling_precheck.py are imported and not changed.
Unattended and restartable like the other jobs: a run whose row exists is skipped, a trained but unscored run is
scored, calibration reads finished runs back, dictionaries are built once and kept. A step that fails is logged and
recorded and never stops the next step; the job then exits 1.

Everything is written under results/r2_cpl/ (rows in runs_couple.jsonl and rows/couple/, dec/, sigma/, pmatch/ and
coupled/ dictionary reports, power_coupled/, couple_calibration.json, couple_status.json, token_identity.json), so no
earlier file is overwritten. Every SAE: TopK, width 16,384, 9.5M generator tokens x 3 epochs, 0.5M held out, data seed
0, the generator of r2_job_sparse2.py (M atoms, L active per token, half-normal values, dense Gaussian share rho).
Z = equal-power dictionary (R Sigma^{1/2}), N = power-matched dictionary V1 (r2_job_pmatch.ensure_dict), C = coupled
power-matched dictionary (coupling_precheck.coupled_start and make_exact).

Steps, in this order (so that a budget cut drops the least important work):
  n13    Part 1. Layer 13, M 8192: N at L = 8, 16, 32 and k = 8, 16, 24, SAE seed 0, at the rho each setting has at
         k = 40 (.43, .43, .42). The V1 dictionary is rebuilt and its report compared with the stored one.
  l12    Part 1. New setting L = 12: Z, then N, at k = 40, calibrated by r2_job_pmatch.calibrate to FVU .288 (tolerance
         .03, first rho .43, Newton slope 0.6, at most three runs each); then N at k = 8, 16, 24 at N's accepted rho.
  c04    Part 2. Layer 0, coupled dictionary of band width w = 0.4 decades (seed 777, at most 200 rounds, power
         tolerance .01). Its atom cloud must agree with the pre-check within .01 in all four windows, or no SAE of that
         dictionary is trained. Generator M 8192, L 16; rho calibrated to FVU .114 (first rho .13, slope .711, V0's at
         layer 0), SAE seed 0; then seeds 1 and 2 at the accepted rho. Latent power on 1M fresh generator tokens for
         the accepted seed-0 SAE.
  z13    Part 1. Layer 13, M 8192: Z at L = 8, 12, 32 and k = 8, 16, 24 (L = 12 at Z's accepted rho from step l12).
  c08    Part 2. As c04 with w = 0.8, seed 0 only.
  tok    Part 3. 2M tokens of the Pile stream (collect_acts.token_batches, shuffle seed 0, ctx 1024, batch 16, BOS
         dropped), first half A, second half B. Datasets, built by r2_job_ladder.load_model and Resid: the random
         embeddings (embR), resid_post of block 0 of the randomly initialised model (randL0, seed 1234) and of trained
         Gemma-2-2B. Mean vector of every token id with at least 5 occurrences in A (other ids: A's global mean);
         share = 1 - sum_B |x - mean_A(id)|^2 / sum_B |x - mean_A|^2, also among the tokens of B whose id has a class
         mean, with that fraction of tokens. Never fails the job: an error (or a token stream that has not delivered
         in 25 minutes) is written to token_identity.json and the job goes on.
  cembR  Descriptive extra. As c08 on the random embeddings: w = 0.4, target FVU .085, first rho .12, slope .61 (the
         equal-power null's on this dataset, from its two calibration runs), seed 0 only.
  m32    Extra. Layer 13, M 32,768, L 16, rho .34: N at k = 8, 16, 24.
No SAE starts later than --budget_min minutes into the job (default 360); scoring, power passes and step tok still run.

Budget on one 32 GB card at about 8 minutes per SAE: 27-35 SAEs in the first five steps, 4-6 in the extras; expected
about 32 SAEs, 4.3 h, plus dictionaries (about 1-4 min each), three power passes and step tok (about 15 min): about
5 h. Disk: 0.15 GB per SAE, 75-300 MB per dictionary, 5 GB of model weights, about 20 MB of results per SAE.

  bash gpu/run_job.sh experiments/r2_job_couple.py 7 20     (pod, HF_TOKEN set for google/gemma-2-2b)
  python experiments/r2_job_couple.py --smoke                (laptop: every step at toy scale, no download)
"""
import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
import r2_common as rc  # noqa: E402
import r2_job_pmatch as pm  # noqa: E402
import r2_pmatch_gen as pg  # noqa: E402
from r2_common import log, py  # noqa: E402

JOB = "couple"
OUT = ROOT / "results" / "r2_cpl"
SRC = ROOT / "results" / "r2"  # saved training Sigma (sigma/), real SAEs' per-latent power (power/), stored reports
GROUP, DICT_DIR = "saes_cpl", ROOT / "cache" / "couple_dicts"
BUDGET_MIN = 360.0
SMOKE = False

DATA = {  # dataset: stats-only model directory, layer in the hook string, Sigma label, real FVU, real seed-0 SAE
    "L13": {"model": "gemma-2-2b-sig", "layer": 13, "label": "gemma-2-2b_L13", "target": 0.288,
            "real": "gemma-2-2b__blocks.13.hook_resid_post__real__w16384__k40__s0"},
    "L0": {"model": "gemma-2-2b-sig", "layer": 0, "label": "gemma-2-2b_L0", "target": 0.114,
           "real": "gemma-2-2b__blocks.0.hook_resid_post__real__w16384__k40__s0"},
    "embR": {"model": "ladder-embR-sig", "layer": 0, "label": "ladder-embR", "target": 0.085,
             "real": "ladder-embR__blocks.0.hook_resid_post__real__w16384__k40__s0"},
}
M_REF, M_BIG, L_REF, K40 = 8192, 32768, 16, 40
KS = [8, 16, 24]
LS_N, LS_Z, L_NEW = [8, 16, 32], [8, 12, 32], 12
RHO13 = {8: 0.43, 16: 0.43, 32: 0.42}  # accepted rho at k = 40, Z and N alike (robust step G, sparse2, pmatch)
RHO_BIG = 0.34  # N at M 32,768 (pmatch2)
L12_RHO1, L12_SLOPE = 0.43, 0.6
CPL = {"c04": ("L0", 0.4, (1, 2), 0.13, 0.711, "2"), "c08": ("L0", 0.8, (), 0.13, 0.711, "2"),
       "cembR": ("embR", 0.4, (), 0.12, 0.61, "extra")}  # dataset, w, extra seeds, first rho, Newton slope, part
CPL_SEED, CPL_ITER, CPL_TOL, CPL_AGREE = 777, 200, 0.01, 0.01
# atom-cloud gamma of the pre-check's exact dictionaries, four windows (results/r2/pilot_power/coupling_precheck.json)
PRECHECK = {("L0", 0.4): [0.4388, 0.4694, 0.4246, 0.4720], ("L0", 0.8): [0.4978, 0.5431, 0.6211, 0.7390],
            ("embR", 0.4): [0.4356, 0.4935, 0.4039, 0.4346]}
REF_REPORT = {"pmV1L13M8192ds0": SRC / "pmatch" / "pmV1L13M8192ds0.json",
              "pmV1L13M32768ds0": ROOT / "results" / "r2_pm2" / "pmatch" / "pmV1L13M32768ds0.json"}
N_TOK, MIN_COUNT, TOK_READ_MIN = 2_000_000, 5, 25
TOK_SETS = ["embR", "randL0", "gemL0"]
COND = {"Z": "sparse", "N": "sparse_pmatch", "C": "sparse_coupled"}
WIN = [str(w) for w in rc.WINDOWS]
STATUS = {"steps": {}, "notes": [], "score_errors": []}
_SIG, _DEV = {}, []


class BudgetSpent(Exception):
    pass


def configure(smoke):
    """Point the imported job at this job's name and output directory; --smoke shrinks every step."""
    global SMOKE, OUT, GROUP, DICT_DIR, M_REF, M_BIG, KS, LS_N, LS_Z, N_TOK, CPL
    if smoke:
        pm.smoke_config()
        SMOKE = True
        OUT, DICT_DIR, GROUP = ROOT / "cache" / "couple_smoke_out", ROOT / "cache" / "couple_smoke_dicts", "couple_smoke"
        M_REF, M_BIG, KS, LS_N, LS_Z, N_TOK = 1024, 2048, [8], [8, 16], [8, 12], 40_000
        CPL = {k: (ds, w, s[:1], r, sl, part) for k, (ds, w, s, r, sl, part) in CPL.items()}
        for ds, d in DATA.items():
            d["model"] = f"couple-smoke-{ds}"
            d["real"] = (f"pmatch-smoke__blocks.{d['layer']}.hook_resid_post__real__w{pm.REAL_WIDTH}__k40__s0"
                         if ds != "embR" else f"couple-smoke-embR__blocks.0.hook_resid_post__real__w{pm.REAL_WIDTH}__k40__s0")
    pm.JOB, pm.OUT, pm.DICT_DIR = JOB, OUT, DICT_DIR
    (OUT / "power").mkdir(parents=True, exist_ok=True)
    if not smoke:  # the real SAEs' power files are the dictionary targets
        for d in DATA.values():
            src, dst = SRC / "power" / f"{d['real']}.npz", OUT / "power" / f"{d['real']}.npz"
            assert src.exists(), f"{src} missing"
            assert (SRC / "sigma" / f"{d['label']}.npz").exists(), f"saved Sigma of {d['label']} missing"
            if not dst.exists():
                shutil.copy2(src, dst)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def job_sha():
    return sha(__file__)


def rel(p):
    p = Path(p)
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)


def hook(ds):
    return f"blocks.{DATA[ds]['layer']}.hook_resid_post"


def can_start():
    return pm.minutes() <= BUDGET_MIN


def done(run):
    return rc.row_path(OUT, JOB, run).exists()


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, path)


def save_status():
    save_json(OUT / "couple_status.json", STATUS)


def note(msg):
    log(msg)
    STATUS["notes"].append(msg)
    save_status()


def save_cal(key, entry):
    f = OUT / "couple_calibration.json"
    cal = json.load(open(f)) if f.exists() else {}
    cal[key] = entry
    save_json(f, cal)


def load_cal(key):
    f = OUT / "couple_calibration.json"
    return (json.load(open(f)) if f.exists() else {}).get(key)


# -------------------------------------------------------------------------------------------- Sigma and power ---
def ensure_stats(ds):
    """stats.npz of this job's stats-only directory, copied from the saved training Sigma (as r2_job_pmatch.py)."""
    d = ROOT / "cache" / "acts" / DATA[ds]["model"] / hook(ds)
    p = d / "stats.npz"
    src = pm.SMOKE["stats"] if SMOKE else SRC / "sigma" / f"{DATA[ds]['label']}.npz"
    assert src.exists(), f"{src} missing"
    if not p.exists():
        d.mkdir(parents=True, exist_ok=True)
        z = np.load(src)
        tmp = d / "stats.tmp.npz"
        np.savez(tmp, mean=z["mean"], cov=z["cov"], n=z["n"])
        os.replace(tmp, p)
        json.dump({"source": str(src), "note": "stats copied from a saved training Sigma"}, open(d / "config.json", "w"))
        log(f"wrote {p} from {src}")
    assert np.array_equal(np.load(p)["cov"], np.load(src)["cov"]), f"{p} differs from {src}"
    return p


def sigma(ds):
    if ds not in _SIG:
        _SIG[ds] = rc.Sigma(ensure_stats(ds), DATA[ds]["label"], OUT)
    return _SIG[ds]


def power_path(ds):
    return OUT / "power" / f"{DATA[ds]['real']}.npz"


def real_power(ds):
    """(power, Rayleigh quotient) of the live latents of the real seed-0 SAE; smoke writes a stand-in when absent."""
    p = power_path(ds)
    if not p.exists():
        assert SMOKE, f"{p} missing"
        pi, rq = pg.standin_power(pm.REAL_WIDTH, 100 + DATA[ds]["layer"] + (50 if ds == "embR" else 0))
        np.savez(p, pi=pi, rayleigh=rq, live=np.ones(len(pi), bool), standin=True)
        log(f"smoke: wrote stand-in power file {p}")
    z = np.load(p)
    live = z["live"].astype(bool)
    return z["pi"][live], z["rayleigh"][live]


def build_dev():
    if not _DEV:
        _DEV.append(pm.build_device())
    return _DEV[0]


# ----------------------------------------------------------------------------------------------- dictionaries ---
def v1_dict(M):
    """The layer-13 V1 dictionary, rebuilt by r2_job_pmatch.ensure_dict (same generator, seed and stopping rule), and
    its report compared with the stored one. Returns (path, tag, row meta)."""
    t = pm.tag("V1", DATA["L13"]["layer"], M, 0)
    real_power("L13")  # smoke: makes the stand-in ensure_dict reads
    dpath = pm.ensure_dict("V1", DATA["L13"]["layer"], M, 0, sigma("L13"), build_dev())
    assert dpath is not None, f"{t}: no real power file"
    rep = json.loads((OUT / "pmatch" / f"{t}.json").read_text())
    keys = ("power", "power_target", "power_share_moved_by_projection", "cov_rel_frob_err_float64",
            "cov_rel_frob_err_float32", "atom_cloud_gamma_fixed", "v0_atom_cloud_gamma_fixed", "spearman_power_rq",
            "real_power_file_sha256", "dict_file_sha256", "iterations", "converged", "final_power_max_abs_log_err",
            "dict_seed")
    dic = {k: rep.get(k) for k in keys} | {"kind": "V1", "tag": t}
    ref = REF_REPORT.get(t)
    if not SMOKE and ref is not None and ref.exists():
        r = json.loads(ref.read_text())
        g = max(abs(rep["atom_cloud_gamma_fixed"][w] - r["atom_cloud_gamma_fixed"][w]) for w in WIN)
        dic["stored_report"] = {"file": rel(ref), "iterations": r["iterations"],
                                "atom_cloud_gamma_fixed": r["atom_cloud_gamma_fixed"],
                                "atom_cloud_gamma_max_abs_diff": g, "share_top1pct": r["power"]["share_top1pct"],
                                "spearman_power_rq": r["spearman_power_rq"],
                                "same_iterations": r["iterations"] == rep["iterations"]}
        if "v1cmp_" + t not in STATUS:
            STATUS["v1cmp_" + t] = dic["stored_report"]
            note(f"{t}: rebuilt in {rep['iterations']} rounds (stored {r['iterations']}), atom-cloud gamma differs "
                 f"from the stored report by at most {g:.2e}")
    else:
        dic["stored_report"] = None
    return dpath, t, dic


def coupled_dict(ds, w):
    """Coupled power-matched dictionary as in coupling_precheck.py: the capped power quantiles V1 uses, atoms sorted by
    power and started on Sigma's eigen-directions at the comonotone index with a Gaussian band of w decades, then V1's
    alternating iteration to exact covariance. Returns (path, tag, row meta), or None when the atom cloud does not
    agree with the pre-check (then no SAE of this dictionary is trained)."""
    import coupling_precheck as cp
    t = f"cpl{ds}w{round(w * 10):02d}"
    path, repf = DICT_DIR / f"{t}.npz", OUT / "coupled" / f"{t}.json"
    if not (path.exists() and repf.exists()):
        t0 = time.time()
        cov = sigma(ds).cov.astype(np.float64)
        lam, U = np.linalg.eigh(cov)
        o = np.argsort(lam)[::-1]
        lam, U = np.clip(lam[o], lam.max() * 1e-10, None), U[:, o]  # as coupling_precheck.load_sigma
        ss = rc.slopes(lam)
        pi, rq = real_power(ds)
        p_share, _ = pg.targets(pi, rq, M_REF)
        p_t, moved = pg.project_majorized(p_share, lam, margin=0.9)
        p_desc = np.sort(p_t)[::-1].copy()
        At = cp.coupled_start(lam, p_desc, w, seed=CPL_SEED)
        start = cp.atom_stats(At, lam, ss)
        Ae, info = cp.make_exact(At, lam, p_desc, max_iter=CPL_ITER, tol=CPL_TOL, log=log)
        st = cp.atom_stats(Ae, lam, ss)
        A = Ae @ U.T  # back to the original coordinates
        A32 = A.astype(np.float32)
        err64 = float(np.linalg.norm(A.T @ A - cov) / np.linalg.norm(cov))
        err32 = float(np.linalg.norm(A32.astype(np.float64).T @ A32.astype(np.float64) - cov) / np.linalg.norm(cov))
        assert err64 < 1e-6, f"{t}: A^T A differs from Sigma ({err64:.2e})"
        p_ach = (Ae ** 2).sum(1)
        rq_ach = (Ae ** 2 * lam).sum(1) / p_ach / lam.mean()
        ref = None if SMOKE else PRECHECK[(ds, w)]
        diff = None if ref is None else float(max(abs(st["gamma"][x] - r) for x, r in zip(WIN, ref)))
        rep = {"kind": "coupled", "tag": t, "dataset": DATA[ds]["label"], "w_decades": w, "seed": CPL_SEED, "M": M_REF,
               "max_iter": CPL_ITER, "power_tol": CPL_TOL, **info, "cov_rel_frob_err_float64": err64,
               "cov_rel_frob_err_float32": err32, "power_share_moved_by_projection": moved,
               "atom_cloud_gamma": st["gamma"], "start_atom_cloud_gamma": start["gamma"],
               "rq_log10_quantiles": st["rq_log10_quantiles"], "spearman_power_rq": st["spearman_power_rq"],
               "share_with_neighbour_cos_above_0.5": st["share_with_neighbour_cos_above_0.5"],
               "power": pg.lorenz(p_ach), "power_target": pg.lorenz(p_desc), "real_power": pg.lorenz(pi),
               "real_spearman_power_rq": pg.spearman(pi, rq), "real_power_file_sha256": sha(power_path(ds)),
               "precheck_atom_cloud_gamma": ref, "max_abs_diff_from_precheck": diff, "agree_tol": CPL_AGREE,
               "agrees_with_precheck": bool(diff is None or diff <= CPL_AGREE), "seconds": time.time() - t0,
               "precheck_sha256": sha(ROOT / "experiments" / "coupling_precheck.py"), "generator_sha256": pm.gen_sha(),
               "job_code_sha256": job_sha(), "built_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        DICT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT / "coupled").mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, A=A32)
        os.replace(tmp, path)
        rep["dict_file_sha256"] = sha(path)
        np.savez_compressed(OUT / "coupled" / f"{t}_atoms.npz", power=p_ach, rq=rq_ach, target=p_desc)
        save_json(repf, rep)
        log(f"{t}: atom-cloud gamma {' / '.join('%.3f' % st['gamma'][x] for x in WIN)}"
            + ("" if diff is None else f", within {diff:.4f} of the pre-check")
            + f", Spearman(power, rq) {st['spearman_power_rq']:.3f}, top-1% power share {rep['power']['share_top1pct']:.3f} "
              f"(real {rep['real_power']['share_top1pct']:.3f}), {rep['iterations']} rounds, {rep['seconds']:.0f}s")
    rep = json.loads(repf.read_text())
    if not rep["agrees_with_precheck"]:
        note(f"{t}: atom cloud differs from the pre-check by {rep['max_abs_diff_from_precheck']:.4f} > {CPL_AGREE}; "
             f"no SAE is trained on this dictionary")
        return None
    return path, t, {k: v for k, v in rep.items() if k not in ("precheck_sha256", "generator_sha256", "job_code_sha256")}


# --------------------------------------------------------------------------------------------- train and score ---
def cli(ds, k, M, L, rho, seed, dpath=None, t=None, save=False):
    return ["--model", DATA[ds]["model"], "--hook", hook(ds), "--cond", "sparse", "--width", pm.WIDTH, "--k", k,
            "--tokens", pm.TOKENS - pm.EVAL, "--eval_tokens", pm.EVAL, "--epochs", pm.EPOCHS, "--seed", seed,
            "--out", f"cache/{GROUP}", "--sparse_M", M, "--sparse_L", L, "--data_seed", 0,
            "--sparse_values", pm.VALUES, "--sparse_rho", rho, *(["--save_params"] if save else []),
            *(["--sparse_dict", rel(dpath), "--sparse_dict_tag", t] if dpath is not None else []), *pm.EXTRA]


def run_dir(c):
    """The directory train_sae.py writes for these arguments (its own parser and naming)."""
    from train_sae import build_parser, run_name
    return ROOT / "cache" / GROUP / run_name(build_parser().parse_args([str(a) for a in c]))


def train(c):
    """Train if needed (never after the budget); returns (eval FVU, run dir)."""
    rd = run_dir(c)
    if not (rd / "train.json").exists():
        if not can_start():
            raise BudgetSpent(f"budget of {BUDGET_MIN:.0f} min spent ({pm.minutes():.0f} min); not starting {rd.name}")
        log(f"train {rd.name} ({pm.minutes():.0f} min into the job)")
        py(ROOT / "train_sae.py", *c)
    return json.load(open(rd / "train.json"))["fvu_eval"], rd


def meta(ds, null, part, step, M, L, rho, dic=None, **kw):
    d = DATA[ds]
    return {"part": part, "step": step, "null": null, "cond": COND[null], "layer": d["layer"], "dataset": d["label"],
            "data": ds, "whitened": False, "model": d["model"], "rho": rho, "fvu_target": d["target"],
            "setting": {"M": M, "L": L, "values": pm.VALUES, "ds": 0, "dict_tag": (dic or {}).get("tag")},
            "dictionary": dic, "job_code_sha256": job_sha(), "pmatch_job_sha256": pm.job_sha(),
            "generator_sha256": pm.gen_sha(), **kw}


def score_safe(rd, sig, m, arrays=None):
    """rc.score in the scorer thread; a failure is logged and recorded instead of surfacing at the next submit."""
    try:
        if arrays is not None:
            (OUT / "power_coupled").mkdir(parents=True, exist_ok=True)
            tmp = OUT / "power_coupled" / f"{rd.name}.tmp.npz"
            np.savez_compressed(tmp, **arrays)
            os.replace(tmp, OUT / "power_coupled" / f"{rd.name}.npz")
        row = rc.score(rd, sig, OUT, JOB, m, n_fix=pm.N_FIX)
        if row["fixed_n_short"]:
            note(f"{rd.name}: {row['n_live']} live latents < {pm.N_FIX}; scored on all live (fixed_n_short)")
    except Exception as e:
        log(f"score {rd.name} FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()}")
        STATUS["score_errors"].append(f"{rd.name}: {type(e).__name__}: {e}")
        save_status()


def submit(scorer, rd, sig, m, arrays=None):
    if not done(rd.name):
        scorer.submit(score_safe, rd, sig, m, arrays)


def k_runs(scorer, ds, null, part, step, M, L, rho, dpath=None, t=None, dic=None):
    """SAE seed 0 at each k of KS for one generator setting at a fixed rho."""
    for k in KS:
        fvu, rd = train(cli(ds, k, M, L, rho, 0, dpath, t))
        submit(scorer, rd, sigma(ds), meta(ds, null, part, step, M, L, rho, dic, matched=None, rho_source="k40"))


def calibrated(scorer, ds, null, part, key, M, L, rho1, slope, dpath=None, t=None, dic=None, power=False):
    """k = 40, SAE seed 0, rho calibrated by r2_job_pmatch.calibrate. Every tried run is scored (step K40 for the
    accepted rho, K40CAL for the others). Returns the accepted rho, or None when the budget allowed no run."""
    T, sig, runs = DATA[ds]["target"], sigma(ds), {}

    def trainf(rho):
        runs[rho] = train(cli(ds, K40, M, L, rho, 0, dpath, t, save=power))
        return runs[rho][0]
    rho, tried, matched, complete = pm.calibrate(trainf, T, rho1, slope, can_start)
    save_cal(key, {"data": ds, "null": null, "M": M, "L": L, "rho": rho, "target": T, "matched": matched,
                   "complete": complete, "rho1": rho1, "slope": slope, "dict_tag": t,
                   "tried": {f"{r:.2f}": f for r, f in sorted(tried.items())}})
    if rho is None:
        return None
    log(f"{key}: rho {rho:.2f}, FVU {tried[rho]:.3f}, target {T:.3f}, {'matched' if matched else 'UNMATCHED'}")
    for r in sorted(tried):
        rd = runs[r][1]
        if done(rd.name):
            continue
        m = meta(ds, null, part, "K40" if r == rho else "K40CAL", M, L, r, dic, matched=bool(abs(tried[r] - T) <= pm.TOL),
                 calibration_complete=complete, setting_key=key)
        arrays = None
        if power and r == rho and (rd / "W_enc.npy").exists():
            from r2_job_robust import power_pass
            scale = json.load(open(rd / "train.json"))["input_scale"]
            pw = power_pass(rd, pm.null_batches(sig, M, L, 0, r, dpath, scale))
            m["power_check"], arrays = pm.power_check(pw, sig, real_power(ds)[0])
            pc = m["power_check"]
            log(f"{rd.name}: SAE latent Spearman(power, rq) {pc['spearman_pi_rq']:.3f}, top-1% power share "
                f"{pc['null']['share_top1pct']:.3f} (real {pc['real']['share_top1pct']:.3f})")
        submit(scorer, rd, sig, m, arrays)
    return rho


# ------------------------------------------------------------------------------------------------------ steps ---
def step_n13(scorer):
    dpath, t, dic = v1_dict(M_REF)
    for L in LS_N:
        k_runs(scorer, "L13", "N", "1", "NK", M_REF, L, RHO13[L], dpath, t, dic)


def step_l12(scorer):
    dpath, t, dic = v1_dict(M_REF)
    calibrated(scorer, "L13", "Z", "1", f"Z|L13|M{M_REF}_L{L_NEW}", M_REF, L_NEW, L12_RHO1, L12_SLOPE)
    rho = calibrated(scorer, "L13", "N", "1", f"N|L13|M{M_REF}_L{L_NEW}", M_REF, L_NEW, L12_RHO1, L12_SLOPE, dpath, t, dic)
    if rho is not None:
        k_runs(scorer, "L13", "N", "1", "NK", M_REF, L_NEW, rho, dpath, t, dic)


def step_z13(scorer):
    for L in LS_Z:
        rho = RHO13.get(L) if L != L_NEW else (load_cal(f"Z|L13|M{M_REF}_L{L_NEW}") or {}).get("rho")
        if rho is None:
            note(f"z13: no accepted rho for Z at L = {L}; its k runs are skipped")
            continue
        k_runs(scorer, "L13", "Z", "1", "ZK", M_REF, L, rho)


def step_coupled(scorer, name):
    ds, w, seeds, rho1, slope, part = CPL[name]
    out = coupled_dict(ds, w)
    if out is None:
        return
    dpath, t, dic = out
    key = f"C|{ds}|w{w:g}|M{M_REF}_L{L_REF}"
    rho = calibrated(scorer, ds, "C", part, key, M_REF, L_REF, rho1, slope, dpath, t, dic, power=True)
    if rho is None:
        return
    for s in seeds:
        fvu, rd = train(cli(ds, K40, M_REF, L_REF, rho, s, dpath, t))
        submit(scorer, rd, sigma(ds), meta(ds, "C", part, "K40SEED", M_REF, L_REF, rho, dic, setting_key=key,
                                           matched=bool(abs(fvu - DATA[ds]["target"]) <= pm.TOL)))


def step_m32(scorer):
    dpath, t, dic = v1_dict(M_BIG)
    k_runs(scorer, "L13", "N", "extra", "NK", M_BIG, L_REF, RHO_BIG, dpath, t, dic)


def token_share(resid, batches, n_tok, vocab):
    """Share of the second half's variance explained by per-token-id means of the first half (see the docstring)."""
    import torch
    d, half = resid.d_model, n_tok // 2
    acc = "cuda" if str(resid.dev).startswith("cuda") else "cpu"
    ids = torch.cat([b[:, 1:].reshape(-1) for b in batches])[:n_tok]
    assert len(ids) == n_tok and int(ids.max()) < vocab
    uniq, cnt = torch.unique(ids[:half], return_counts=True)
    lut = torch.full((vocab,), -1, dtype=torch.long)
    lut[uniq] = torch.arange(len(uniq))
    lut = lut.to(acc)
    S = torch.zeros(len(uniq), d, dtype=torch.float64, device=acc)
    sA = torch.zeros(d, dtype=torch.float64, device=acc)

    def acts(lo, hi):
        """(token ids, float64 activations) of stream positions [lo, hi), batch by batch, BOS dropped."""
        n = 0
        for b in batches:
            m = b[:, 1:].numel()
            a0, a1 = max(lo, n), min(hi, n + m)
            if a0 < a1:
                with torch.no_grad():
                    x = resid(b)[:, 1:].reshape(-1, d).float()[a0 - n:a1 - n].to(acc).double()
                yield ids[a0:a1].to(acc), x
            n += m
            if n >= hi:
                break

    for i, x in acts(0, half):
        S.index_add_(0, lut[i], x)
        sA += x.sum(0)
    cnt = cnt.to(acc).double()
    has = cnt >= MIN_COUNT
    mean_cls, mean_a = S / cnt[:, None], sA / half
    num = den = num_c = den_c = 0.0
    n_c = n_b = 0
    for i, x in acts(half, n_tok):
        j = lut[i]
        cov = (j >= 0) & has[j.clamp_min(0)]
        e1 = (x - torch.where(cov[:, None], mean_cls[j.clamp_min(0)], mean_a[None, :])).pow(2).sum(1)
        e0 = (x - mean_a).pow(2).sum(1)
        num, den = num + float(e1.sum()), den + float(e0.sum())
        num_c, den_c = num_c + float(e1[cov].sum()), den_c + float(e0[cov].sum())
        n_c, n_b = n_c + int(cov.sum()), n_b + len(i)
    return {"share": 1 - num / den, "share_tokens_with_class_mean": 1 - num_c / den_c,
            "fraction_of_B_tokens_with_class_mean": n_c / n_b, "n_A": half, "n_B": n_b,
            "n_ids_in_A": int(len(uniq)), "n_class_means": int(has.sum()), "min_count": MIN_COUNT,
            "mean_sq_dev_B": den / n_b, "d": d}


def read_batches(stream, n, minutes):
    """The first n batches of a token stream, read in a thread so that a stalled download cannot hold the job."""
    import threading
    got = []

    def run():
        for _ in range(n):
            got.append(next(stream))
    th = threading.Thread(target=run, daemon=True)
    th.start()
    th.join(60 * minutes)
    if th.is_alive() or len(got) < n:
        raise TimeoutError(f"token stream gave {len(got)} of {n} batches in {minutes} min")
    return got


def step_tok(scorer):
    """Part 3. Never raises: an error is written to token_identity.json and the job goes on."""
    out = OUT / "token_identity.json"
    if out.exists() and json.loads(out.read_text()).get("status") == "done":
        return
    res = {"status": "not run", "n_tokens": N_TOK, "min_count": MIN_COUNT, "job_code_sha256": job_sha(),
           "ladder_job_sha256": sha(ROOT / "experiments" / "r2_job_ladder.py"), "datasets": {}}
    try:
        import torch
        import r2_job_ladder as lad
        if SMOKE:
            lad.smoke_config()
        lad.DATASETS["gemL0"] = {"model": "gemma-2-2b", "layer": 0, "site": "resid_post", "weights": "trained",
                                 "extra_k": False, "desc": "resid_post of block 0 of trained Gemma-2-2B"}
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        dtype = getattr(torch, lad.DTYPE)
        res |= {"ctx": lad.CTX, "batch": lad.BATCH, "dtype": lad.DTYPE, "device": dev,
                "token_stream": ("synthetic Zipf(1.1), smoke" if SMOKE else
                                 "monology/pile-uncopyrighted via collect_acts.token_batches, shuffle seed 0")}
        batches = None
        for name in TOK_SETS:
            t0 = time.time()
            ds = lad.DATASETS[name]
            model, tok, info = lad.load_model(name)
            vocab = model.config.vocab_size
            if ds["weights"] == "random_init":
                info["block0_sha256"] = lad.module_hash(model.model.layers[0])
            if batches is None:
                n_b = math.ceil(N_TOK / ((lad.CTX - 1) * lad.BATCH))
                if SMOKE:
                    stream = lad.synthetic_batches(lad.SMOKE["vocab"], lad.CTX, lad.BATCH, 0)
                else:
                    from collect_acts import token_batches
                    stream = token_batches(tok, lad.CTX, lad.BATCH, 0)
                batches = read_batches(stream, n_b, TOK_READ_MIN)
                log(f"tok: {n_b} batches of {lad.BATCH} x {lad.CTX} tokens read, {time.time() - t0:.0f}s")
            resid = lad.Resid(model, ds["site"], ds["layer"], dev, dtype)
            r = token_share(resid, batches, N_TOK, vocab)
            res["datasets"][name] = r | {"description": ds["desc"], "site": ds["site"], "layer": ds["layer"],
                                         "weights": info, "seconds": time.time() - t0}
            log(f"tok {name}: share {r['share']:.4f}, among tokens with a class mean {r['share_tokens_with_class_mean']:.4f} "
                f"({100 * r['fraction_of_B_tokens_with_class_mean']:.1f}% of B, {r['n_class_means']} class means), "
                f"{time.time() - t0:.0f}s")
            del resid, model
            gc.collect()
            if dev == "cuda":
                torch.cuda.empty_cache()
            save_json(out, res | {"status": "partial"})
        chk = res["datasets"]["embR"]["share_tokens_with_class_mean"]
        res |= {"status": "done", "check_embR_share_with_class_mean": chk, "check_ok": bool(abs(chk - 1) < 1e-3)}
    except Exception as e:
        res |= {"status": "not run", "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
        log(f"tok FAILED (the job goes on): {type(e).__name__}: {e}\n{traceback.format_exc()}")
    save_json(out, res)


STEPS = [("n13", step_n13), ("l12", step_l12), ("c04", lambda s: step_coupled(s, "c04")), ("z13", step_z13),
         ("c08", lambda s: step_coupled(s, "c08")), ("tok", step_tok), ("cembR", lambda s: step_coupled(s, "cembR")),
         ("m32", step_m32)]


def main():
    global BUDGET_MIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--budget_min", type=float, default=None, help="no SAE starts after this many minutes (default 360)")
    ap.add_argument("--steps", nargs="*", default=None, help="step names (default: all, in order)")
    a = ap.parse_args()
    configure(a.smoke)
    if a.budget_min is not None:
        BUDGET_MIN = a.budget_min
    log(f"job {JOB}: git {rc.git_hash()}, job sha256 {job_sha()[:12]}, pmatch job {pm.job_sha()[:12]}, generator "
        f"{pm.gen_sha()[:12]}, pre-check {sha(ROOT / 'experiments' / 'coupling_precheck.py')[:12]}, out {OUT}, "
        f"{rc.disk_free_gb():.0f} GB free, budget {BUDGET_MIN:.0f} min")
    STATUS["job_code_sha256"] = job_sha()
    scorer = rc.Scorer()
    for name, fn in STEPS:
        if a.steps and name not in a.steps:
            continue
        t0 = pm.minutes()
        log(f"step {name} ({t0:.0f} min into the job)")
        try:
            fn(scorer)
            state = {"state": "done"}
        except BudgetSpent as e:
            log(f"step {name}: {e}")
            state = {"state": "budget", "note": str(e)}
        except Exception as e:
            log(f"step {name} FAILED: {type(e).__name__}: {e}\n{traceback.format_exc()}")
            state = {"state": "failed", "error": f"{type(e).__name__}: {e}"}
        STATUS["steps"][name] = state | {"start_min": t0, "end_min": pm.minutes()}
        save_status()
    scorer.finish()
    save_status()
    failed = [n for n, s in STATUS["steps"].items() if s["state"] == "failed"]
    log(f"results {OUT}: {rc.du_gb(OUT):.2f} GB")
    states = ", ".join(n + " " + s["state"] for n, s in STATUS["steps"].items())
    log(f"JOB DONE couple ({pm.minutes():.0f} min; steps {states}; {len(STATUS['score_errors'])} score errors)")
    sys.exit(1 if failed or STATUS["score_errors"] else 0)


if __name__ == "__main__":
    main()
