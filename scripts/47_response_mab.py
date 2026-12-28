"""44 again (same controller, same budget, same patients and seeds) on the bursty twins with the refitted response to DBS settings (46): is the controller still
worth it, and which setting wins now?  usage: 47_response_mab.py run CONTROLLER_DIR | report"""
import sys, json, pickle, time, importlib; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]; from multiprocessing import get_context
import numpy as np
from pdtwin.brain import *
B, R46 = importlib.import_module("44_bursty_mab"), importlib.import_module("46_dbs_response"); OLD, OUT = ROOT / "results/mab_burst", ROOT / "results/mab_response"; N = B.NAMES
def prepare(pool):
    pm = lambda f, J: pool.map(f, J, chunksize=1); (OUT / "twins").mkdir(parents=True, exist_ok=True); resp = json.load(open(ROOT / "results/dbs_settings/response.json"))
    for f in sorted((OLD / "twins").glob("*.pkl")):
        g = OUT / "twins" / f.name
        if g.exists(): continue
        t0 = time.time(); z = pickle.load(open(f, "rb")); D = z["twins"]; S = np.array(pm(B.score, [(d, *x, 9500 + s) for d in D for x in ((130, 0), (130, 1000)) for s in range(8)])).reshape(8, 2, 8).mean(-1)
        T = [R46.refit(d, resp, s[1] / s[0], pm) for d, s in zip(D, S)]; Q = np.array(pm(B.F39.look, [(d, *x, 30000 + 100 * i + s) for i, d in enumerate(T) for x in B.GRID for s in range(2)])).reshape(8, len(B.GRID), 2)
        pickle.dump(dict(id=z["id"], twins=T, donor=z["donor"], coarse=Q), open(g, "wb")); print(z["id"], "coverage", [(d["electrode"]["coverage"], n["electrode"]["coverage"]) for d, n in zip(D, T)], f"{time.time()-t0:.0f}s", flush=True)
def run(cdir):
    with get_context("spawn").Pool(4) as pool: prepare(pool)
    B.OUT = OUT; B.prepare = lambda pool: None; B.run(cdir)
def report():
    X, PB, A = {}, {}, {}
    for f in sorted(OUT.glob("r*.pkl")):
        for w, d in (("refit", OUT), ("before", OLD)):
            z = pickle.load(open(d / f.name, "rb"))
            for i, nm in enumerate(N[:11]):
                k = nm.split()[0]; A.setdefault((w, k), []).append(z["arms"][i])
                for h in ((i % 2,) if i < 8 else (0, 1)): o = list(z["halves"][1 - h]); X.setdefault((w, k), {}).setdefault(z["id"], []).append((z["reward"][i, o] - z["reward"][11, o]).mean()); PB.setdefault((w, k), []).append((z["pb"][i, o].mean(-1) / z["pb"][11, o].mean(-1)).mean())
    G = {k: np.array([np.mean(v[p]) for p in sorted(v)]) for k, v in X.items()}; n = len(G["refit", "team"]); b = np.random.default_rng(0).integers(0, n, (5000, n)); ci = lambda x: f"{x.mean():+.4f} [{np.percentile(x[b].mean(1),2.5):+.4f} {np.percentile(x[b].mean(1),97.5):+.4f}] {np.sum(x>0):2d}/{n}"; print(f"{n} patients. Gain over no DBS on unseen twins, 95% CI")
    for k in ("team", "single", "grid", "coarse", "everybody", "clinical", "low"):
        a = np.array(A["refit", k]); print(f"{k:10s} refit {ci(G['refit', k])} p_beta x{np.mean(PB['refit', k]):.3f} | before {G['before', k].mean():+.4f} x{np.mean(PB['before', k]):.3f} | chosen: median {np.median(a, 0)}, below 100 Hz {np.mean(a[:,0]<100):.0%} (before {np.mean(np.array(A['before', k])[:,0]<100):.0%}), off {np.mean(a[:,1]==0):.0%}")
        for r in ("clinical", "everybody", "team"):
            if r != k and k not in ("clinical", "low"): print(f"             minus {r:10s} refit {ci(G['refit', k]-G['refit', r])} | before {ci(G['before', k]-G['before', r])}")
    print("everybody's setting by round", sorted(map(tuple, A["refit", "everybody"])))
if __name__ == "__main__": run(str(Path(sys.argv[2]).resolve())) if sys.argv[1] == "run" else report()
