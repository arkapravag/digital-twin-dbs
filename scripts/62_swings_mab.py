"""47 again on the same twins, but with the slow swings of beta fitted by the corrected rule (59): do the controller results hold?  Everything else is unchanged, and
settings are scored without swings, so scores already made in 47 and 50 are reused.  Then: TWINS=swings 56_short_search.py, TWINS=swings 55_adaptive_ramps.py.
usage: 62_swings_mab.py prepare | run CONTROLLER_DIR | report"""
import sys, pickle, time, importlib; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]; from multiprocessing import get_context
import numpy as np
from pdtwin.brain import *
S47 = importlib.import_module("47_response_mab"); B = S47.B; OLD, OUT = ROOT / "results/mab_response", ROOT / "results/mab_swings"
def prepare():
    (OUT / "twins").mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(4) as pool:
        pm = lambda f, J: pool.map(f, J, chunksize=1)
        for f in sorted((OLD / "twins").glob("*.pkl")):
            g = OUT / "twins" / f.name
            if g.exists(): continue
            t0 = time.time(); z = pickle.load(open(f, "rb")); pbw = pickle.load(open(ROOT / f"results/brains/c1_{z['donor']}.pkl", "rb"))["train"]["off_rest"]["pbw"]; T = [fit_fluctuations(d, {d["reference"]: dict(pbw=pbw)}, pm) for d in z["twins"]]
            Q = np.array(pm(B.F39.look, [(d, *x, 30000 + 100 * i + s) for i, d in enumerate(T) for x in B.GRID for s in range(2)])).reshape(8, len(B.GRID), 2)
            S = pickle.load(open(f.with_suffix(".scores"), "rb")); S.update(zip(B.GRID, np.array(pickle.load(open(ROOT / "results/prior_search" / f.name, "rb")), float))); pickle.dump(S, open(g.with_suffix(".scores"), "wb"))
            pickle.dump(dict(id=z["id"], twins=T, donor=z["donor"], coarse=Q), open(g, "wb")); sd = lambda D: [round(d["modes"][d["reference"]]["dyn"]["sd"], 2) for d in D]; print(z["id"], "slow sd", sd(z["twins"]), "->", sd(T), f"{time.time()-t0:.0f}s", flush=True)
if __name__ == "__main__":
    if sys.argv[1] == "prepare": prepare()
    elif sys.argv[1] == "run": B.OUT = OUT; B.prepare = lambda pool: None; B.run(str(Path(sys.argv[2]).resolve()))
    else: S47.OLD, S47.OUT = OLD, OUT; S47.report()      # "refit" = new swings, "before" = 47
