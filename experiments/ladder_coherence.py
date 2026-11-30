"""Off-diagonal coherence of decoder covariances in Sigma's eigenbasis, for the ladder SAEs and the trained references.

Run:  python experiments/ladder_coherence.py        (CPU, about a minute; reads results/r2/dec and results/r2/sigma)
Writes results/r2/pilot_power/ladder_coherence.json.

For a stored decoder covariance C (centred, live latents) and Sigma = U diag(lam) U^T, D = U^T C U. Per rank window:
  coh         n_live * mean over j != k in the window of D_jk^2 / (D_jj D_kk)   (the measure of Appendix "Local analyses";
              reproduces basis_reweight_vs_rotation.json: 4.423 / 0.556 at layer 13 and 6.108 / 0.277 at layer 0, ranks 31-450)
  diag_share  share of the window block's squared entries on its diagonal
  gamma_eig   slope of C's eigenvalues / slope of lam
  gamma_sdiag slope of the sorted diagonal of D / slope of lam
A cloud of n independent points whose covariance is diagonal in this basis gives coh = 1 (checked below).
"""
import glob, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEC, SIG = ROOT / "results/r2/dec", ROOT / "results/r2/sigma"
WIN = [(3, 50), (10, 150), (30, 450), (100, 1000)]
SETS = [("embT", "ladder-embT.npz", "ladder-embT__blocks.0"), ("embR", "ladder-embR.npz", "ladder-embR__blocks.0"),
        ("randL0", "ladder-rand_L0.npz", "ladder-rand__blocks.0"), ("randL13", "ladder-rand_L13.npz", "ladder-rand__blocks.13"),
        ("gemmaL0", "gemma-2-2b_L0.npz", "gemma-2-2b__blocks.0"), ("gemmaL13", "gemma-2-2b_L13.npz", "gemma-2-2b__blocks.13")]


def basis(name):
    lam, U = np.linalg.eigh(np.load(SIG / name)["cov"])
    o = np.argsort(lam)[::-1]
    return lam[o], U[:, o]


def slope(v, a, b):
    return np.polyfit(np.log10(np.arange(a + 1, b + 1)), np.log10(v[a:b]), 1)[0]


def coherence(Dm, n, a, b):
    sub = Dm[a:b, a:b]
    dd = np.diag(sub)
    off = ~np.eye(b - a, dtype=bool)
    return float(n * (sub ** 2 / np.outer(dd, dd))[off].mean()), float((dd ** 2).sum() / (sub ** 2).sum())


def measure(path, lam, U):
    z = np.load(path)
    C, n = z["cov"].astype(np.float64), int(z["n_live"])
    Dm = U.T @ C @ U
    ev, sd = np.sort(np.linalg.eigvalsh(C))[::-1], np.sort(np.diag(Dm))[::-1]
    out = {"n_live": n}
    for a, b in WIN:
        coh, share = coherence(Dm, n, a, b)
        out[str((a, b))] = {"coh": coh, "diag_share": share, "gamma_eig": float(slope(ev, a, b) / slope(lam, a, b)),
                            "gamma_sdiag": float(slope(sd, a, b) / slope(lam, a, b))}
    return out


def main():
    res = {}
    for name, sg, pre in SETS:
        lam, U = basis(sg)
        files = set(glob.glob(str(DEC / f"{pre}.hook_resid_post__real__w16384__k*")))
        files |= set(glob.glob(str(DEC / f"{pre}.hook_resid_post__sparse__w16384__k40__*M8192__L16*")))
        files |= set(glob.glob(str(DEC / f"{pre.replace('2b__', '2b-sig__')}.hook_resid_post__sparse__w16384__k40__*")))
        for f in sorted(files):
            tag = Path(f).name.split("hook_resid_post__")[1].replace("__w16384", "").replace(".npz", "")
            if name.startswith("gemma") and tag.startswith("real") and "__k40__" not in tag:
                continue
            res[f"{name}|{tag}"] = o = measure(f, lam, U)
            print(f"{name:8s} {tag:78s} n={o['n_live']:5d} coh 31-450 {o['(30, 450)']['coh']:6.2f}  101-1000 {o['(100, 1000)']['coh']:6.2f}")
    # reference: independent points with a covariance that is diagonal in Sigma's basis
    lam, U = basis("ladder-embR.npz")
    z = np.load(DEC / "ladder-embR__blocks.0.hook_resid_post__real__w16384__k40__s0.npz")
    d = np.clip(np.diag(U.T @ z["cov"].astype(np.float64) @ U), 1e-12, None)
    X = np.random.default_rng(0).standard_normal((int(z["n_live"]), d.size)) * np.sqrt(d)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    Dm = np.cov(X.T)
    res["iid_reference"] = {str(w): coherence(Dm, X.shape[0], *w)[0] for w in WIN}
    print("iid reference", res["iid_reference"])
    json.dump(res, open(ROOT / "results/r2/pilot_power/ladder_coherence.json", "w"), indent=1)


if __name__ == "__main__":
    main()
