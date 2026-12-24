"""Refine the twins of 22_validate_brains.py (bias trim; electrode from the DBS spectrum) and replay the same held-out tests.
Fitting still sees only the training data: cohort 2 uses DBS while SITTING; standing and walking stay unseen.  usage: 24_refine_brains.py [max files per cohort]"""
import sys, glob, pickle, time, importlib; sys.path[:0] = [".", "scripts"]
from multiprocessing import get_context; from pathlib import Path
import numpy as np
from pdtwin.brain import *
V = importlib.import_module("22_validate_brains"); OUT = Path("results/brains_refined"); OUT.mkdir(exist_ok=True)
if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 99; A, B = (sorted(glob.glob(f"results/brains/c{c}_*.pkl"))[:N] for c in (1, 2)); F = [f for i in range(max(len(A), len(B))) for f in B[i:i+1] + A[i:i+1]]
    with get_context("spawn").Pool(4) as pool:
        pm = lambda f, J: pool.map(f, J, chunksize=2)
        for f in F:
            g = OUT / Path(f).name
            if g.exists(): continue
            t0 = time.time(); z = pickle.load(open(f, "rb")); d = trim(z["twin"], pm); te, J, K = z["test"], [], []
            if z["cohort"] == 1:
                for k, w in z["sim"]:
                    if w == "replay": continue
                    mode = "on_rest" if w == "medonly" else {"on_rest": 1, "off_move": 1} if k == "on_move" else k.replace("rest2", "rest"); J += [(d, [(40, mode)], s, True, None) for s in range(4)]; K += [(k, w)] * 4
                p = te["off_rest"]["pbw"][::2]; h = np.exp(-.5 * (np.arange(-4, 5) / 1.5)**2); c = np.exp(np.convolve(np.pad(np.log(p), 4, "edge"), h / h.sum(), "valid")); n = min(120, int(len(p) * .95))
                J += [(d, [(n, "off_rest")], 70 + s, False, ((np.arange(len(p)) + .5) * .95, c)) for s in range(3)]; K += [("off_rest", "replay")] * 3
            else:
                d = fit_electrode(d, [dict(mode="off_sit", ratio=te["dbs_sit"]["pb"] / z["train"]["off_sit"]["pb"], S=te["dbs_sit"]["S"], S0=z["train"]["off_sit"]["S"])], pm)
                for q in ("sit", "stand", "walk"):
                    for m in ("off", "dbs"): J += [(d, [(20, f"off_{q}", *((130, 1000) if m == "dbs" else (0, 0)))], s, False, None) for s in range(5)]; K += [(f"{m}_{q}", "free")] * 5
            out = {}
            for k, r in zip(K, pool.map(V.play, J, chunksize=1)): out.setdefault(k, []).append(r)
            pickle.dump({**z, "twin": d, "sim": out}, open(g, "wb")); print(Path(f).stem, d["electrode"], f"{time.time()-t0:.0f}s", flush=True)
    print("DONE")
