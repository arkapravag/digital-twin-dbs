"""The twins' slow swings of beta are too small because their slow state is set from one lag (0.95 s) only.  Fit it to several seconds instead (brain.fit_slow).
c1: 20 patients, 94 patient-conditions, set on the fitted half, scored on the UNSEEN half, against the bursty twins of 42.
usage: 59_slow_swings.py own | fit | report"""
import sys, glob, pickle, time; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]; from multiprocessing import get_context
import numpy as np
from pdtwin.brain import *
from pdtwin import brain as BR
IN, OUT = ROOT / "results/brains_burst", ROOT / "results/brains_slow"; F = [Path(f) for f in sorted(glob.glob(str(IN / "c1_*.pkl")))]; NS = 4
pc = lambda p: [np.log(p[::2][i:i + 40]) for i in range(0, len(p[::2]) - 39, 40)]
def own():
    """p_beta of every twin without slow and fast state (cached): what the circuit and its bursts do alone."""
    Z = [pickle.load(open(f, "rb"))["twin"] for f in F]; K = [(i, m, s) for i, d in enumerate(Z) for m in d["modes"] for s in range(NS)]
    with get_context("spawn").Pool(4) as p: R = p.map(BR._steady, [(Z[i], m, 500 + s) for i, m, s in K], chunksize=1)
    pickle.dump({(F[i].name, m, s): r for (i, m, s), r in zip(K, R)}, open(OUT / "own.pkl", "wb"))
def fit():
    O = pickle.load(open(OUT / "own.pkl", "rb")); D = []
    for f in F:
        z, q = pickle.load(open(f, "rb"))["twin"], pickle.load(open(ROOT / "results/brains" / f.name, "rb")); D.append(fit_fluctuations(z, q["train"], None, own={m: autocov_lags([O[f.name, m, s] for s in range(NS)]) for m in z["modes"]}))
    import importlib; play = importlib.import_module("42_bursts").play; K = [(i, m, s) for i, d in enumerate(D) for m in d["modes"] for s in range(NS)]      # same seeds and length as in 42
    with get_context("spawn").Pool(4) as p: R = p.map(play, [(D[i], m, s, None) for i, m, s in K], chunksize=1)
    pickle.dump(dict(twins={f.name: d for f, d in zip(F, D)}, sim={(F[i].name, m, s): r for (i, m, s), r in zip(K, R)}), open(OUT / "fit.pkl", "wb"))
def fair():
    """Old and new twins again, every twin and condition with its OWN noise seeds.  (38 and 42 used seeds 0-3 for all; those four happen to swing 20 % less and
    forget faster than the state they are drawn from, which made all twins look too steady.)"""
    import importlib; play = importlib.import_module("42_bursts").play; N = pickle.load(open(OUT / "fit.pkl", "rb"))["twins"]; W = dict(old={f.name: pickle.load(open(f, "rb"))["twin"] for f in F}, new=N); K = [(f.name, m) for f in F for m in W["old"][f.name]["modes"]]; J = [(w, *k, 10000 + 10 * i + s) for w in W for i, k in enumerate(K) for s in range(NS)]
    with get_context("spawn").Pool(4) as p: R = p.map(play, [(W[w][n], m, s, None) for w, n, m, s in J], chunksize=1)
    pickle.dump({(w, n, m, s % 10): r for (w, n, m, s), r in zip(J, R)}, open(OUT / "fair.pkl", "wb"))
def report():
    N = pickle.load(open(OUT / "fair.pkl", "rb")); A, ids, C = [], [], []; sm = lambda x, n: np.convolve(x, np.ones(n) / n, "valid").std(); sh = lambda S: np.log(smooth(S) / smooth(S).mean())
    for f in F:
        z, q = pickle.load(open(f, "rb")), pickle.load(open(ROOT / "results/brains" / f.name, "rb"))
        for m in z["twin"]["modes"]:
            if m not in q["test"] or not pc(q["test"][m]["pbw"]) or not pc(q["train"][m]["pbw"]): continue
            te = q["test"][m]; old, new = ([N[w, f.name, m, s] for s in range(NS)] for w in ("old", "new")); row = []; X = [pc(te["pbw"]), pc(q["train"][m]["pbw"]), [np.log(r[0]) for r in old], [np.log(r[0]) for r in new]]; mean = [te["pb"], q["train"][m]["pb"], *(np.mean([r[0] for r in w]) for w in (old, new))]; S = [te["S"][:70], q["train"][m]["S"][:70], *(np.mean([r[1] for r in w], 0) for w in (old, new))]
            for x, p, w in zip(X, mean, S): row.append([np.sqrt(np.mean([y.var() for y in x])), np.mean([sm(y, 5) for y in x]), np.mean([sm(y, 10) for y in x]), np.log(p / te["pb"]), np.corrcoef(sh(w), sh(S[0]))[0, 1]])
            A.append(row); ids.append(z["id"]); C.append([autocov_lags([np.exp(y) for y in x]) for x in X])
    A, ids, C = np.array(A), np.array(ids), np.array(C); u = sorted(set(ids)); b = np.random.default_rng(0).integers(0, len(u), (5000, len(u))); print(len(u), "patients,", len(A), "patient-conditions, against the unseen half")
    for i, n in enumerate(("patient, unseen half", "patient, fitted half", "twin before", "twin after")):
        print(f"{n:21s}", " | ".join(f"{k} SD {np.median(A[:,i,j]):.3f} (x{np.exp(np.median(np.log(A[:,i,j]/A[:,0,j]))):.2f}, error {100*np.median(abs(np.log(A[:,i,j]/A[:,0,j]))):.0f}%, r {np.corrcoef(np.log(A[:,i,j]), np.log(A[:,0,j]))[0,1]:+.2f})" for j, k in enumerate(("1 s", "5 s", "10 s"))), f"| mean p_beta bias {100*A[:,i,3].mean():+.1f}% median error {100*np.median(abs(A[:,i,3])):.1f}% | spectrum r {np.median(A[:,i,4]):.2f} | autocorr", (C[:, i].mean(0) / C[:, i, 0].mean())[1:6].round(2))
    ci = lambda x: (lambda v: f"{v.mean():+.3f} [{np.percentile(v[b].mean(1),2.5):+.3f} {np.percentile(v[b].mean(1),97.5):+.3f}]")(np.array([x[ids == p].mean() for p in u])); e = lambda i, j: abs(np.log(A[:, i, j] / A[:, 0, j])) if j < 3 else abs(A[:, i, 3])
    print("after - before, abs log error, 95% CI over patients:", " | ".join(f"{k} {ci(e(3, j) - e(2, j))}" for j, k in enumerate(("1 s", "5 s", "10 s", "mean p_beta"))), "| spectrum r", ci(A[:, 3, 4] - A[:, 2, 4]))
    print("log size against the unseen half (0 = right on average):", " | ".join(f"{k} before {ci(np.log(A[:, 2, j] / A[:, 0, j]))} after {ci(np.log(A[:, 3, j] / A[:, 0, j]))} fitted half {ci(np.log(A[:, 1, j] / A[:, 0, j]))}" for j, k in enumerate(("1 s", "5 s", "10 s"))))
if __name__ == "__main__": dict(own=own, fit=fit, fair=fair, report=report)[sys.argv[1]]()
