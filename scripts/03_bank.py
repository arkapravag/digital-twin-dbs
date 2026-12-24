"""Simulation bank: Sobol samples of the 12 circuit parameters, 5.5 s each. Saved in chunks."""
import sys, time, os; sys.path.insert(0, ".")
from multiprocessing import Pool
from scipy.stats import qmc
from pdtwin.twin import *
def f(a):
    i, u = a; o = run(to_params(u), tmax=5500, seed=i)
    g, s = summarize(o), summarize(o, "vsn")
    return g["S"][:70], s["S"][:70], g["cv"], s["cv"], o["rate"]
if __name__ == "__main__":
    n = int(sys.argv[1]); U = qmc.Sobol(len(NAMES), seed=7).random(n); U[::8, NAMES.index("noise_sd")] = 0
    C = 1024
    with Pool(4) as p:
        for c in range(0, n, C):
            t = time.time(); r = p.map(f, [(i, U[i]) for i in range(c, min(n, c + C))], chunksize=8)
            np.savez(f"results/bank_{c:06d}.npz", U=U[c:c+C], gi=np.array([q[0] for q in r], np.float32), sn=np.array([q[1] for q in r], np.float32),
                     cv=np.array([q[2:4] for q in r]), rate=np.array([q[4] for q in r]))
            print(c, time.time() - t, flush=True)
