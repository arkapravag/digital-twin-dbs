"""Refine the twins of 22_validate_brains.py (electrode position and coverage from the DBS spectrum) and replay the same held-out tests.
Cohort 2 only.  Fitting sees DBS while SITTING; standing and walking stay unseen.  usage: 24_refine_brains.py"""
import sys, glob, pickle, time, importlib; sys.path[:0] = [".", "scripts"]
from multiprocessing import get_context; from pathlib import Path
import numpy as np
from pdtwin.brain import *
V = importlib.import_module("22_validate_brains"); OUT = Path("results/brains_refined"); OUT.mkdir(exist_ok=True)
if __name__ == "__main__":
    F = sorted(glob.glob("results/brains/c2_*.pkl"))
    with get_context("spawn").Pool(4) as pool:
        pm = lambda f, J: pool.map(f, J, chunksize=2)
        for f in F:
            g = OUT / Path(f).name
            if g.exists(): continue
            t0 = time.time(); z = pickle.load(open(f, "rb")); te, J, K = z["test"], [], []
            d = fit_electrode(z["twin"], [dict(mode="off_sit", ratio=te["dbs_sit"]["pb"] / z["train"]["off_sit"]["pb"], S=te["dbs_sit"]["S"], S0=z["train"]["off_sit"]["S"])], pm)
            for q in ("sit", "stand", "walk"):
                for m in ("off", "dbs"): J += [(d, [(20, f"off_{q}", *((130, 1000) if m == "dbs" else (0, 0)))], s, False, None) for s in range(5)]; K += [(f"{m}_{q}", "free")] * 5
            out = {}
            for k, r in zip(K, pool.map(V.play, J, chunksize=1)): out.setdefault(k, []).append(r)
            pickle.dump({**z, "twin": d, "sim": out}, open(g, "wb")); print(Path(f).stem, d["electrode"], f"{time.time()-t0:.0f}s", flush=True)
    print("DONE")
