"""Fresh-seed checks of the calibrated DBS coupling: per-patient coverage, and dose/frequency response of released twins."""
import sys, pickle; sys.path.insert(0, ".")
from multiprocessing import Pool
import numpy as np
from pdtwin.twin import *; from pdtwin.model import stim_gains; from pdtwin.closedloop import COVERAGE, SPREAD
AMP = [0, 100, 200, 300, 500, 1000, 3000]; FRQ = [20, 60, 180]
def f(a): p, g, fr, am, s = a; return summarize(run(p, tmax=5500, seed=s, freq=fr, amp=am, stim_gain=g))["pb"]
if __name__ == "__main__":
    z = np.load("results/dbs_calibration.npz"); G = z["grid"]; r = z["pb"][..., 0].mean(2); r = r / r[:, :1]; J = [j for j, g in enumerate(G) if g[1] == .7]; real = z["real"]
    F = pickle.load(open("results/dbs_cohort_twins.pkl", "rb")); C = [G[J[int(np.argmin(abs(np.log(r[i, J] / real[i]))))]][0] for i in range(len(F))]; S = range(8000, 8004)
    T = pickle.load(open("results/fit_main.pkl", "rb"))["fits"][::3]; K = [(130, a) for a in AMP] + [(q, 1000) for q in FRQ]
    A = [(x["params"], stim_gains(c, .7, i), 130, am, s) for i, (x, c) in enumerate(zip(F, C)) for am in (0, 1000) for s in S]
    B = [(t["params"], stim_gains(COVERAGE, SPREAD, i), q, a, s) for i, t in enumerate(T) for q, a in K for s in (1, 2)]
    with Pool(4) as p: Q = p.map(f, A + B, chunksize=8)
    a = np.array(Q[:len(A)]).reshape(len(F), 2, len(S)).mean(2); t = a[:, 1] / a[:, 0]; e = 100 * abs(np.log(t / real)); g = 100 * abs(np.log(np.median(real) / real))
    print(f"own coverage, fresh seeds: DBS ratio error median {np.median(e):.1f}% (constant guess {np.median(g):.1f}%), r={np.corrcoef(t, real)[0,1]:.2f}")
    b = np.array(Q[len(A):]).reshape(len(T), len(K), 2).mean(2); b = b / b[:, :1]; np.savez("results/dbs_calibrated_response.npz", cond=K, ratio=b)
    for j, k in enumerate(K): print(k, "median", np.median(b[:, j]).round(2), "IQR", np.percentile(b[:, j], [25, 75]).round(2))
