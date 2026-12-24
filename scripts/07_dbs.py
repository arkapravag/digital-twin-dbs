"""Open-loop DBS dose/frequency response of the fitted OFF twins (pulse shape of bgn_step.m).
usage: 07_dbs.py <tag>"""
import sys, pickle; sys.path.insert(0, ".")
from multiprocessing import Pool
import numpy as np
from pdtwin.twin import *
AMP = [0, 50, 100, 200, 300, 500, 1000, 2000, 3000, 5000]; FRQ = [20, 60, 90, 130, 160, 180]
COND = [(130, a) for a in AMP] + [(f, a) for f in FRQ if f != 130 for a in (300, 3000)]
def f(a):
    b, (fr, am), s = a; o = run(apply_med(b["params"], b["med"], 0), tmax=5500, seed=s, freq=fr, amp=am)
    return (np.nan,) * 2 + (np.full(4, np.nan),) if not o["ok"] else (summarize(o)["pb"], summarize(o, "vsn")["pb"], o["rate"])
if __name__ == "__main__":
    tag = sys.argv[1]; F = pickle.load(open(f"results/fit_{tag}.pkl", "rb"))["fits"]; S = (70_000, 70_001)
    F = F + [dict(id="default pd=1", params=base_params(1), med=dict.fromkeys(MNAMES, 0.))]
    with Pool(4) as p: R = p.map(f, [(b, c, s) for b in F for c in COND for s in S], chunksize=8)
    sh = (len(F), len(COND), len(S)); G = np.array([r[0] for r in R]).reshape(sh).mean(2); N = np.array([r[1] for r in R]).reshape(sh).mean(2); Q = np.array([r[2] for r in R]).reshape(*sh, 4).mean(2)
    np.savez(f"results/dbs_{tag}.npz", ids=[b["id"] for b in F], cond=COND, gpi=G, stn=N, rate=Q)
    print(f"== {tag}: p_beta(GPi) with DBS / without; median [IQR] over twins, fraction of twins suppressed")
    for j, c in enumerate(COND):
        r = G[:-1, j] / G[:-1, 0]; q = N[:-1, j] / N[:-1, 0]
        print(f"{c[0]:4d} Hz {c[1]:5d}: GPi {np.median(r):.2f} [{np.percentile(r,25):.2f},{np.percentile(r,75):.2f}] {np.mean(r<.9):.0%} | STN {np.median(q):.2f} | default model GPi {G[-1,j]/G[-1,0]:.2f} | STN rate {np.median(Q[:-1,j,1]):.0f}")
