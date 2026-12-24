"""How do coverage and spread of stimulation shape the DBS dose response of the released twins?"""
import sys, pickle; sys.path.insert(0, ".")
from multiprocessing import Pool
import numpy as np
from pdtwin.twin import *; from pdtwin.model import stim_gains
AMP = [0, 100, 200, 300, 500, 1000, 2000, 3000, 5000]
CFG = [(1, 0), (1, .5), (1, 1), (1, 1.5), (.1, 0), (.2, 0), (.3, 0), (.4, 0), (.5, 0), (.6, 0), (.8, 0), (.4, .7)]
def f(a):
    b, c, am, s = a; o = run(b["params"], tmax=5500, seed=s, freq=130, amp=am, stim_gain=stim_gains(*c, seed=s))
    return summarize(o)["pb"], summarize(o, "vsn")["pb"]
if __name__ == "__main__":
    F = pickle.load(open("results/fit_main.pkl", "rb"))["fits"][::2]; S = (70_000, 70_001)
    J = [(b, c, a, s) for c in CFG for b in F for a in AMP for s in S]
    with Pool(4) as p: R = np.array(p.map(f, J, chunksize=16)).reshape(len(CFG), len(F), len(AMP), len(S), 2).mean(3)
    np.savez("results/stim_sweep.npz", cfg=CFG, amp=AMP, R=R)
    print("median p_beta(DBS)/p_beta(none), 130 Hz; real patients 0.88 [0.77,0.98]\n            amp", AMP[1:])
    for i, c in enumerate(CFG):
        for k, n in enumerate(("GPi", "STN")): q = R[i, :, 1:, k] / R[i, :, :1, k]; print(f"cover {c[0]:.1f} spread {c[1]:.1f} {n}", np.median(q, 0).round(2), "IQR@1000", np.percentile(q[:, 4], [25, 75]).round(2))
