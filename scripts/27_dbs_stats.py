"""Patient-level bootstrap (hemispheres of one patient stay together) of the unseen DBS-effect error; negative = first is better.  PD30 standing is left out: its published DBS and OFF spectra are the same recording."""
import glob, pickle, sys; sys.path.insert(0, ".")
import numpy as np
from pdtwin.brain import *
pb = lambda q, k: np.mean([x[0].mean() for x in q["sim"][k, "free"]]); L = lambda D: [pickle.load(open(f, "rb")) for f in sorted(glob.glob(D + "/c2_*.pkl"))]; A, B = L("results/brains"), L("results/brains_refined")
real = lambda q, s: np.log(q["test"]["dbs_" + s]["pb"] / q["test"]["off_" + s]["pb"]); eff = lambda q, s: np.log(pb(q, "dbs_" + s) / pb(q, "off_" + s)); ids = np.array([q["id"].split("-")[0] for q in B]); U = sorted(set(ids)); rng = np.random.default_rng(0)
R = {s: np.array([real(q, s) for q in B]) for s in ("sit", "stand", "walk")}
for s in R: R[s][R[s] == 0] = np.nan
def E(f): return np.nanmean([np.abs(f(s) - R[s]) for s in ("stand", "walk")], 0)
e = dict(refined=E(lambda s: np.array([eff(q, s) for q in B])), before=E(lambda s: np.array([eff(q, s) for q in A])), copy=E(lambda s: R["sit"]), median=E(lambda s: np.array([np.nanmedian(R[s][ids != i]) for i in ids])), none=E(lambda s: 0))
print("mean |error| over standing+walking:", {k: round(float(v.mean()), 3) for k, v in e.items()})
bs = [np.concatenate([np.flatnonzero(ids == u) for u in rng.choice(U, len(U))]) for _ in range(5000)]
np.set_printoptions(precision=3)
for sel, n in ((np.ones(30, bool), "all 30"), (np.arange(30) >= 6, "24 not in pilot")):
    for k in ("before", "copy", "median", "none"):
        d = e["refined"] - e[k]; x = [d[i[sel[i]]].mean() for i in bs]; print(f" {n}: refined - {k:7s} {d[sel].mean():+.3f}  95% CI [{np.percentile(x,2.5):+.3f} {np.percentile(x,97.5):+.3f}]")
