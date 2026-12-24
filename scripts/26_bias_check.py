"""Is the p_beta bias against the FITTED target real or due to test seeds shared by all patients?  Fresh seeds, different for every patient."""
import sys, glob, pickle; from pathlib import Path; sys.path.insert(0, "."); from multiprocessing import get_context
import numpy as np
from pdtwin.brain import *
from pdtwin.brain import _play_pb
if __name__ == "__main__":
    F = [Path(f).name for f in sorted(glob.glob("results/brains_refined/*.pkl"))][:12]; J, K = [], []
    for i, f in enumerate(F):
        for v in ("brains", "brains_refined"):
            d = pickle.load(open(f"results/{v}/{f}", "rb"))["twin"]; m = d["reference"]
            for name, S in (("shared", range(4)), ("fresh", range(20000 + 100 * i, 20008 + 100 * i))): J += [(d, m, s, 30) for s in S]; K += [(v, name, i, d["modes"][m]["p_beta"])] * len(S)
    with get_context("spawn").Pool(4) as p: R = p.map(_play_pb, J, chunksize=1)
    for v in ("brains", "brains_refined"):
        for n in ("shared", "fresh"):
            L = [np.array([np.log(r / k[3]) for r, k in zip(R, K) if k[:3] == (v, n, i)]) for i in range(len(F))]; e = np.array([np.log(np.exp(x).mean()) for x in L])
            print(f"{v:15s} {n:6s} seeds: bias {e.mean():+.3f} +- {e.std(ddof=1)/len(e)**.5:.3f}, mean |error| {np.abs(e).mean():.3f}, seed-to-seed SD {np.mean([x.std(ddof=1) for x in L]):.3f}", e.round(3))
