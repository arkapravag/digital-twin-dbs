"""Does the best DBS setting depend on the uncertain parts of the response (46)?  Same patients, 3 of their 8 twins, same seeds; only the response changes:
scale .35 (London alone) or .9 (Berlin alone), and width .2 or .5 (how far the 60 Hz amplification reaches; an assumption).  Coverage is matched again to the
patient's own clinical DBS effect every time.  Scored without fluctuation, bursts on.
usage: 48_response_sensitivity.py run | report CONTROLLER_DIR"""
import sys, pickle, time, importlib; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]; from multiprocessing import get_context
import numpy as np
from pdtwin.brain import *
B, R46 = importlib.import_module("44_bursty_mab"), importlib.import_module("46_dbs_response"); OLD, IN, OUT = (ROOT / "results" / x for x in ("mab_burst", "mab_response", "response_sensitivity"))
SET = [(130, 0)] + [(f, a) for f in (55, 90, 130, 180) for a in (250, 500, 1000, 2000)]; VAR = {"base": {}, "scale .35": dict(scale=.35), "scale .9": dict(scale=.9), "width .2": dict(width=.2), "width .5": dict(width=.5)}; NT, NS = 3, 2
def run():
    OUT.mkdir(exist_ok=True)
    with get_context("spawn").Pool(4) as pool:
        pm = lambda f, J: pool.map(f, J, chunksize=1)
        for f in sorted((IN / "twins").glob("*.pkl")):
            g = OUT / f.name
            if g.exists(): continue
            t0 = time.time(); D = pickle.load(open(f, "rb"))["twins"][:NT]; O = pickle.load(open(OLD / "twins" / f.name, "rb"))["twins"][:NT]
            S = np.array(pm(B.score, [(d, *x, 9500 + s) for d in O for x in ((130, 0), (130, 1000)) for s in range(8)])).reshape(NT, 2, 8).mean(-1); T = {}
            for k, v in VAR.items(): T[k] = D if not v else [R46.refit(d, {**d["electrode"]["response"], **v}, s[1] / s[0], pm, start=d["electrode"]["coverage"] * (1.5 if k == "scale .35" else 1.)) for d, s in zip(D, S)]
            P = np.array(pool.map(B.score, [(d, *x, 13000 + s) for k in VAR for d in T[k] for x in SET for s in range(NS)], chunksize=2)).reshape(len(VAR), NT, len(SET), NS)
            pickle.dump(dict(id=f.stem, pb=P, clinical=S, coverage={k: [d["electrode"]["coverage"] for d in v] for k, v in T.items()}), open(g, "wb")); print(f.stem, f"{time.time()-t0:.0f}s", flush=True)
    print("DONE")
def report(cdir):
    sys.path.insert(0, cdir); import helpers as H; B.M.no_free_gap(H); Z = [pickle.load(open(f, "rb")) for f in sorted(OUT.glob("c2_*.pkl"))]; P = np.array([z["pb"].mean((1, 3)) for z in Z]); n = len(Z)
    W = np.array([[[B.M.reward(p, a, H) for p, a in zip(v, SET)] for v in z] for z in P]); G = W - W[..., :1]; b = np.random.default_rng(0).integers(0, n, (5000, n)); c = SET.index((130, 1000)); print(n, "patients")
    for i, k in enumerate(VAR):
        g = G[:, i]; o = np.argsort(-g.mean(0))[:4]; print(f"\n{k}: coverage {np.mean([z['coverage'][k] for z in Z]):.2f}, at 1: {np.mean([np.array(z['coverage'][k])>.98 for z in Z]):.0%}, clinical p_beta x{np.exp(np.log(P[:,i,c]/P[:,i,0]).mean()):.3f} (own {np.exp(np.mean([np.log(z['clinical'][:,1]/z['clinical'][:,0]).mean() for z in Z])):.3f})")
        for j in o: d = g[:, j] - g[:, c]; print(f"  {SET[j]} gain over off {g[:, j].mean():+.4f}, minus clinical {d.mean():+.4f} [{np.percentile(d[b].mean(1),2.5):+.4f} {np.percentile(d[b].mean(1),97.5):+.4f}] {np.sum(d>0)}/{n}, best over bootstrap {np.mean(g[b].mean(1).argmax(1)==j):.0%}")
        print("  clinical gain", f"{g[:, c].mean():+.4f}", "| best per patient", [SET[x] for x in g.argmax(1)])
        print("  p_beta ratio", {s: round(float(np.exp(np.log(P[:, i, j] / P[:, i, 0]).mean())), 2) for j, s in enumerate(SET) if j})
if __name__ == "__main__": run() if sys.argv[1] == "run" else report(str(Path(sys.argv[2]).resolve()))
