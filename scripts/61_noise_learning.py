"""Does learning the trial noise help the search (pdtwin/search.py)?  Synthetic brains whose rewards are those of the 80 twins, prior without that patient, no simulation.
usage: 61_noise_learning.py"""
import sys, json; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); from multiprocessing import Pool
import numpy as np
from pdtwin.search import Search, PRIOR, PB0, PB1
Z = json.load(open(PRIOR))["reward"]; CUT = (25, 50, 100, 200)
def one(a):
    p, t, sd, how = a; T = np.array(Z[p][t]); s = Search(exclude=[p], noise=.11 if how else None, seed=t); g = np.random.default_rng(100 + t); o = []
    for i in range(CUT[-1]):
        f, x = s.suggest(); k = s.index(f, x); s.add(f, x, max(1., PB0 - (T[k] + sd * g.standard_normal() - s.cost[k]) / .7 * (PB1 - PB0)))
        if i + 1 in CUT: b = s.best(200); o.append(T.max() - T[s.index(b["freq"], b["amp"])])
    return o
if __name__ == "__main__":
    J = [(p, t, sd, how) for sd in (.04, .11, .25) for how in (1, 0) for p in Z for t in range(8)]
    with Pool(4) as q: R = np.array(q.map(one, J)).reshape(3, 2, 10, 8, len(CUT)).mean(3)
    b = np.random.default_rng(0).integers(0, 10, (5000, 10))
    for i, sd in enumerate((.04, .11, .25)):
        for k, c in enumerate(CUT): d = R[i, 1, :, k] - R[i, 0, :, k]; print(f"true noise {sd:.2f}, {c:3d} trials: reward lost vs the true best, assumed .11 {R[i,0,:,k].mean():.4f}, learned {R[i,1,:,k].mean():.4f}, difference {d.mean():+.4f} [{np.percentile(d[b].mean(1),2.5):+.4f} {np.percentile(d[b].mean(1),97.5):+.4f}]")
