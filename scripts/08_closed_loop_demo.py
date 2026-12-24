"""Closed-loop demo: simple threshold (on/off) DBS against continuous DBS on fitted twins.
usage: 08_closed_loop_demo.py <tag> [workers]"""
import sys, pickle; sys.path.insert(0, ".")
from multiprocessing import Pool
import numpy as np
from pdtwin.closedloop import TwinPatient
F, A, N = 130, 1000, 40
def f(b):
    out = {}
    for mode in ("none", "continuous", "adaptive"):
        t = TwinPatient(b["params"], b["med"], seed=5); amp = A if mode == "continuous" else 0; pb, ir = [], []
        for k in range(N):
            med = 0. if k < N // 2 else 1.                       # patient takes levodopa half way
            o = t.step(F if amp else 0, amp, med); pb.append(o["p_beta_rel"]); ir.append(o["i_rms"])
            if mode == "adaptive": amp = A if (o["p_beta_rel"] > 1.25 if not amp else np.random.default_rng(k).random() < .5) else 0
        out[mode] = (pb, ir)
    return b["id"], out
if __name__ == "__main__":
    B = pickle.load(open(f"results/fit_{sys.argv[1]}.pkl", "rb"))["fits"]; B = [b for b in B if b["sim"]["OFF"]["pb"] > 1.4 * 107520]
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 4) as p: R = p.map(f, B, chunksize=1)
    pickle.dump(R, open(f"results/closedloop_{sys.argv[1]}.pkl", "wb"))
    for m in ("none", "continuous", "adaptive"):
        q = np.array([r[1][m][0] for r in R]); i = np.array([r[1][m][1] for r in R]); h = N // 2
        print(f"{m:10s} n={len(R)} p_beta/healthy OFF {q[:, 1:h].mean():.2f} ON {q[:, h+1:].mean():.2f} | rms current OFF {i[:, :h].mean():.0f} ON {i[:, h:].mean():.0f}")
