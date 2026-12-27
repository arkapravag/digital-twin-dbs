"""Do twins fluctuate like the patient?  Cohort 1: fluctuations set on the fitted half, compared with the unseen half, before and after `fit_fluctuations`.
usage: 38_fluctuations.py gain | run | report      (gain: how known fluctuations put into a twin show up in 1-s p_beta; the constants in fit_fluctuations)"""
import sys, glob, json, pickle, time; from pathlib import Path; sys.path.insert(0, ".")
from multiprocessing import get_context
import numpy as np
from pdtwin.brain import *
OUT = Path("results/brains_fluct"); NS = 4
def play(a):
    d, m, s = a; o = Brain(d).simulate([(40, m)], seed=s); return o["p_beta"], np.mean([np.abs(np.fft.rfft(w - w.mean()))[:70] * 100 for w in o["vgi"].astype(float).reshape(40, -1)[:, -NW:]], 0)
def gain():
    Z = [pickle.load(open(f, "rb"))["twin"] for f in sorted(glob.glob("results/brains/c1_*.pkl"))[::2]]; C = [None] + [(.2, r, 0.) for r in (.4, .55, .7, .85)] + [(0., .7, .2)]; J = []
    for c in C:
        for d in Z: d = json.loads(json.dumps(d)); d["modes"]["off_rest"]["dyn"] = dict(sd=c[0], rho=c[1], jitter=c[2]) if c else dict(sd=0., rho=.5); J += [(d, "off_rest", 600 + s) for s in range(3)]
    with get_context("spawn").Pool(4) as pool: P = [r[0] for r in pool.map(play, J, chunksize=1)]
    A = np.array([autocov(P[i:i + 3]) for i in range(0, len(P), 3)]).reshape(len(C), len(Z), 2); M = np.array([np.log(np.mean(P[i:i + 3])) for i in range(0, len(P), 3)]).reshape(len(C), len(Z))
    for i, c in enumerate(C[1:], 1): e = (A[i] - A[0]) / .04; print(f"sd {c[0]} rho {c[1]} jitter {c[2]}: gain at lag 0 {e[:,0].mean():.2f}+-{e[:,0].std()/len(Z)**.5:.2f}, lag 1 {e[:,1].mean():.2f}+-{e[:,1].std()/len(Z)**.5:.2f}, mean p_beta {100*(M[i]-M[0]).mean():+.1f}% (with the -variance/2 correction)")
def run():
    OUT.mkdir(exist_ok=True)
    with get_context("spawn").Pool(4) as pool:
        for f in sorted(glob.glob("results/brains/c1_*.pkl")):
            g = OUT / Path(f).name
            if g.exists(): continue
            t0 = time.time(); z = pickle.load(open(f, "rb")); d = fit_fluctuations(z["twin"], z["train"], lambda f, J: pool.map(f, J, chunksize=1)); K = [(m, s) for m in d["modes"] for s in range(NS)]      # same seeds as in 22
            R = pool.map(play, [(d, *k) for k in K], chunksize=1); sim = {}
            for k, r in zip(K, R): sim.setdefault((k[0], "free"), []).append(r)
            pickle.dump(dict(id=z["id"], twin=d, sim=sim), open(g, "wb")); print(z["id"], {m: (round(v["dyn"]["sd"], 2), round(v["dyn"]["jitter"], 2)) for m, v in d["modes"].items()}, f"{time.time()-t0:.0f}s", flush=True)
def report():
    F = sorted(OUT.glob("c1_*.pkl")); A = []; sm = lambda x: np.convolve(np.log(x), np.ones(5) / 5, "valid").std(); sh = lambda S: np.log(smooth(S) / smooth(S).mean())
    for f in F:
        new, z = pickle.load(open(f, "rb")), pickle.load(open("results/brains/" + f.name, "rb"))
        for m in z["twin"]["modes"]:
            if m not in z["test"]: continue
            te, tr = z["test"][m], z["train"][m]; row = []
            pc = lambda p: [q for q in (p[::2][i:i + 40] for i in range(0, len(p[::2]) - 39, 40))]
            if not pc(te["pbw"]) or not pc(tr["pbw"]): continue
            for X, S in ((pc(te["pbw"]), te["S"][:70]), (pc(tr["pbw"]), tr["S"][:70]), *(([r[0] for r in q["sim"][m, "free"]], np.mean([r[1] for r in q["sim"][m, "free"]], 0)) for q in (z, new))):
                c = autocov(X); row.append([c[0]**.5, c[1] / c[0], np.mean([sm(x) for x in X]), np.mean([x.mean() for x in X]), np.corrcoef(sh(S), sh(te["S"][:70]))[0, 1]])
            row = np.array(row); row[:, 3] = np.log([te["pb"], tr["pb"], row[2, 3], row[3, 3]]) - np.log(te["pb"]); A.append((z["id"], row))
    ids = np.array([a[0] for a in A]); A = np.array([a[1] for a in A]); u = sorted(set(ids)); b = np.random.default_rng(0).integers(0, len(u), (5000, len(u))); print(f"{len(u)} patients, {len(A)} patient-modes; medians over patient-modes, against the UNSEEN half")
    for i, n in enumerate(("patient, unseen half", "patient, fitted half", "twin before", "twin after")):
        e = lambda j: np.median(np.abs(np.log(A[:, i, j] / A[:, 0, j]))) * 100; r = lambda j: np.corrcoef(np.log(A[:, i, j]), np.log(A[:, 0, j]))[0, 1]
        print(f"{n:22s} SD of 1-s log p_beta {np.median(A[:,i,0]):.3f} (error {e(0):.0f}%, r {r(0):.2f}) | 5-s SD {np.median(A[:,i,2]):.3f} (error {e(2):.0f}%, r {r(2):.2f}) | lag-1 corr {np.median(A[:,i,1]):+.2f} | mean p_beta bias {100*A[:,i,3].mean():+.1f}%, error {100*np.median(np.abs(A[:,i,3])):.1f}% | spectrum r {np.median(A[:,i,4]):.2f}")
    ci = lambda x: (lambda v: f"{v.mean():+.3f} [{np.percentile(v[b].mean(1),2.5):+.3f} {np.percentile(v[b].mean(1),97.5):+.3f}]")(np.array([x[ids == p].mean() for p in u])); L = lambda i, j: np.abs(np.log(A[:, i, j] / A[:, 0, j]))
    print("after - before, mean abs log error, 95% CI over patients: 1-s SD", ci(L(3, 0) - L(2, 0)), "| 5-s SD", ci(L(3, 2) - L(2, 2)), "| mean p_beta", ci(np.abs(A[:, 3, 3]) - np.abs(A[:, 2, 3])), "| spectrum r", ci(A[:, 3, 4] - A[:, 2, 4]))
if __name__ == "__main__": dict(gain=gain, run=run, report=report)[sys.argv[1]]()
