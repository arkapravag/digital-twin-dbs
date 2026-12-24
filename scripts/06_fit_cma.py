"""Direct optimisation on the simulator (no emulator): CMA-ES over 12 circuit + 3 medication parameters.

Same targets, bounds, loss and final selection as 04_fit.py. Cold start from the centre of the
parameter space (unless --warm), so no information from the simulation bank is used.
usage: 06_fit_cma.py <tag> [--gens G] [--ids a,b,...] [--warm <tag2>]
  --warm: start from the solutions of another fit with a small step size; the starting point stays in
          the final shortlist, so polishing can only be accepted if it wins on the selection seeds.
"""
import sys, pickle, time, warnings; sys.path.insert(0, "."); warnings.filterwarnings("ignore")
from multiprocessing import Pool
import numpy as np, cma
from pdtwin.twin import *
G = int(sys.argv[sys.argv.index("--gens") + 1]) if "--gens" in sys.argv else 40
WARM = sys.argv[sys.argv.index('--warm') + 1] if '--warm' in sys.argv else None
POP = 10 if WARM else 12; BAD = 1e4

def evaluate(u, m, tg, seeds, tmax):
    L = .15 * float(np.sum((m / .5)**2)); d = {}
    for med, st in ((0, "OFF"), (1, "ON")):
        if st not in tg: continue
        R = [run(apply_med(to_params(u), dict(zip(MNAMES, m)), med), tmax=tmax, seed=s) for s in seeds]
        if not all(r["ok"] for r in R): return BAD, d
        q = [summarize(r) for r in R]
        s = dict(S=np.mean([x["S"] for x in q], 0), cv=np.mean([x["cv"] for x in q]), pb=float(np.mean([x["pb"] for x in q]))); rt = np.mean([r["rate"] for r in R], 0)
        L += float(loss_terms(s, rt, tg[st]).sum()); d[st] = dict(S=s["S"][:70], cv=s["cv"], rate=rt, pb=s["pb"])
    return L, d

def fit(h):
    ref = h["rec"]["fit", "OFF"]; tg = {s: target(h["rec"]["fit", s], ref) for s in ("OFF", "ON") if ("fit", s) in h["rec"]}
    t0 = time.time(); m0 = (np.array([.25, .1, .1]) - MLO) / (MHI - MLO); D = len(NAMES); seed = sum(map(ord, h["id"]))
    x0, sg = np.r_[np.full(D, .5), m0], .25
    if WARM:
        b = next(b for b in pickle.load(open(f"results/fit_{WARM}.pkl", "rb"))["fits"] if b["id"] == h["id"])
        x0, sg = np.clip(np.r_[b["u"], (b["m"] - MLO) / (MHI - MLO)], .001, .999), .05
    es = cma.CMAEvolutionStrategy(x0, sg, dict(bounds=[0, 1], popsize=POP, seed=seed, verbose=-9))
    tr = []; arch = []
    for g in range(G):                 # fresh network/noise seed every generation, shared within it
        X = es.ask(); f = [evaluate(x[:D], MLO + x[D:] * (MHI - MLO), tg, [seed * 1000 + g], 5500.)[0] for x in X]
        es.tell(X, f); arch += list(zip(f, X)); tr.append(min(f))
    top = [x for _, x in sorted(arch, key=lambda a: a[0])[:5]] + [np.clip(es.mean, 0, 1)] + ([x0] if WARM else [])
    best = None
    for x in top:
        m = MLO + x[D:] * (MHI - MLO); L, d = evaluate(x[:D], m, tg, range(10_000, 10_004), 8500.)
        if best is None or L < best["L"]: best = dict(id=h["id"], u=x[:D], m=m, L=L, sim=d, params=to_params(x[:D]), med=dict(zip(MNAMES, m)))
    best["trace"] = tr; best["n_sims"] = G * POP * len(tg); best["sec"] = time.time() - t0
    return best

if __name__ == "__main__":
    H = pickle.load(open("data/patients.pkl", "rb"))
    if "--ids" in sys.argv: H = [h for h in H if h["id"] in sys.argv[sys.argv.index("--ids") + 1].split(",")]
    out = []
    with Pool(4) as p:
        for b in p.imap(fit, H, chunksize=1):
            out.append(b); print(b["id"], f"loss {b['L']:.2f}  {b['n_sims']} sims {b['sec']:.0f}s", flush=True)
            pickle.dump(dict(fits=out, args=sys.argv), open(f"results/fit_{sys.argv[1]}.pkl", "wb"))
    print("DONE", np.median([b["L"] for b in out]), flush=True)
