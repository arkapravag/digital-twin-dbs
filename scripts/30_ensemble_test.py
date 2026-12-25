"""Ensembles for one hemisphere per patient of cohort 2 (zenodo 19371521), fitted on sit/stand/walk OFF + DBS while SITTING.
Saves DBS effects in the unseen postures and dose maps.  usage: 30_ensemble_test.py [max patients]"""
import sys, glob, pickle, time; from pathlib import Path; sys.path.insert(0, "."); from multiprocessing import get_context
import numpy as np
from pdtwin.ensemble import *
OUT = Path("results/ensembles"); FR, AM = (55, 90, 130, 180), (250, 500, 1000, 2000, 3500, 5000)
def pbm(a): d, mode, f, amp, seed, sec = a; return float(Brain(d).simulate([(sec, mode, f, amp)], seed=seed)["p_beta"].mean())
if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); F, seen = [], set()
    for f in sorted(glob.glob("results/brains_refined/c2_*.pkl")):
        p = Path(f).stem.split("-")[0]
        if p not in seen: seen.add(p); F.append(f)
    with get_context("spawn").Pool(4) as pool:
        em = load_emulator(); pm = lambda f, J: pool.map(f, J, chunksize=2)
        for f in F[:int(sys.argv[1]) if len(sys.argv) > 1 else 99]:
            g = OUT / Path(f).name
            if g.exists(): continue
            t0 = time.time(); z = pickle.load(open(f, "rb")); T, te = z["train"], z["test"]
            D = fit_ensemble(T, em, pm, dbs=[dict(mode="off_sit", ratio=te["dbs_sit"]["pb"] / T["off_sit"]["pb"], S=te["dbs_sit"]["S"], S0=T["off_sit"]["S"])], log=lambda *a: print(*a, flush=True)); t1 = time.time()
            K = [(i, f"off_{q}", *c, 100 * i + s, 20) for i in range(len(D)) for q in ("sit", "stand", "walk") for c in ((0, 0), (130, 1000)) for s in range(4)]; P = np.array(pool.map(pbm, [(D[k[0]], *k[1:]) for k in K], chunksize=1)).reshape(len(D), 3, 2, 4)
            K = [(i, "off_sit", a, b, 5000 + 100 * i + s, 10) for i in range(len(D)) for a in FR for b in AM for s in range(2)]; M = np.array(pool.map(pbm, [(D[k[0]], *k[1:]) for k in K], chunksize=2)).reshape(len(D), len(FR), len(AM), 2)
            pickle.dump(dict(id=z["id"], twins=D, posture=P, dose=M, freqs=FR, amps=AM, real={q: te[f"dbs_{q}"]["pb"] / te[f"off_{q}"]["pb"] for q in ("sit", "stand", "walk")}, real_off={q: te[f"off_{q}"]["pb"] for q in ("sit", "stand", "walk")}), open(g, "wb"))
            print(z["id"], len(D), f"fit {t1-t0:.0f}s tests {time.time()-t1:.0f}s", flush=True)
    print("DONE")
