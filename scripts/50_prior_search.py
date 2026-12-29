"""One setting for everybody beats every search per patient (47).  (1) CEILING: how much could a perfect choice per patient add in these twins?  Needs all 25 grid
settings scored on all 80 twins.  (2) HEAD START: start each patient's search from the other nine patients' results (mean and covariance of their 25 rewards) and
update it with this patient's trials (Gaussian posterior; no tuned number).  Uses the plain grid's trials recorded in 47, cut after 25 ... 1358 trials, so plain and
head-start searches see exactly the same data.  Scored on the 4 twins of the patient that were not used.
usage: 50_prior_search.py run | report CONTROLLER_DIR"""
import sys, pickle, time, importlib; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]; from multiprocessing import get_context
import numpy as np
B = importlib.import_module("44_bursty_mab"); IN, OUT = ROOT / "results/mab_response", ROOT / "results/prior_search"; GRID = B.GRID; NG = len(GRID); CUT = (0, 25, 50, 100, 200, 400, 800, 1358)
def run():
    OUT.mkdir(exist_ok=True)
    with get_context("spawn").Pool(4) as pool:
        for f in sorted((IN / "twins").glob("*.pkl")):
            g = OUT / f.name
            if g.exists(): continue
            t0 = time.time(); D = pickle.load(open(f, "rb"))["twins"]; S = pickle.load(open(f.with_suffix(".scores"), "rb")); U = [a for a in GRID if a not in S]      # same seeds as the settings scored in 47
            R = np.array(pool.map(B.score, [(d, *a, 12000 + s) for a in U for d in D for s in range(6)], chunksize=4)).reshape(len(U), 8, 6); S.update(zip(U, R)); pickle.dump(np.array([S[a] for a in GRID], np.float32), open(g, "wb")); print(f.stem, len(U), f"{time.time()-t0:.0f}s", flush=True)
    print("DONE")
def posterior(mu, C, I, Y, sd):
    """Mean of the 25 rewards given trials I (setting) and Y (reward) per twin; every twin has its own unknown offset."""
    i = np.concatenate(I); y = np.concatenate(Y); t = np.concatenate([np.full(len(x), k) for k, x in enumerate(I)])
    if not len(i): return mu
    K = C[np.ix_(i, i)] + 1e2 * (t[:, None] == t) + np.eye(len(i)) * sd**2; return mu + C[:, i] @ np.linalg.solve(K, y - mu[i])
def report(cdir):
    sys.path.insert(0, cdir); import helpers as H; B.M.no_free_gap(H); F = sorted(OUT.glob("c2_*.pkl")); names = [f.stem[3:] for f in F]; n = len(F); P = np.array([pickle.load(open(f, "rb")) for f in F]).mean(-1)      # patient x setting x twin
    W = np.array([[[B.M.reward(x, a, H) for x in v] for v, a in zip(p, GRID)] for p in P]); G = W - W[:, :1]; b = np.random.default_rng(0).integers(0, n, (5000, n)); ci = lambda x: f"{x.mean():+.4f} [{np.percentile(x[b].mean(1),2.5):+.4f} {np.percentile(x[b].mean(1),97.5):+.4f}] {np.sum(x>1e-9)}/{n}"
    A = G.mean(2); ev = np.array([np.delete(A, i, 0).mean(0).argmax() for i in range(n)]); r = np.arange(n); base = A[r, ev]; print(n, "patients; everybody's setting", [GRID[x] for x in ev]); c = GRID.index((130, 1000))
    half = [np.array([(G[i][:, o].mean(1)[G[i][:, k].mean(1).argmax()] - G[i][ev[i]][list(o)].mean()) for i in r]) for k, o in (((0, 2, 4, 6), (1, 3, 5, 7)), ((1, 3, 5, 7), (0, 2, 4, 6)))]
    print("CEILING, gain over no DBS: clinical", ci(A[:, c]), "| everybody", ci(base), "| perfect choice on all 8 twins", ci(A.max(1)), "\n  perfect minus everybody", ci(A.max(1) - base), "| perfect on 4 twins, scored on the other 4, minus everybody", ci(np.mean(half, 0))); print("  best per patient", dict(zip(names, [GRID[x] for x in A.argmax(1)])), (A.max(1) - base).round(3))
    Q = np.array([pickle.load(open(f, "rb")) for f in F]); w = lambda k: np.array([[[B.M.reward(x, a, H) for x in v] for v, a in zip(p, GRID)] for p in Q[..., k].mean(-1)]); U, V = w([0, 1, 2]), w([3, 4, 5]); s = []      # chosen on 3 seeds, scored on the other 3
    for x, y in ((U, V), (V, U)): s.append([[y[i, x[i, :, k].argmax(), k] - y[i, ev[i], k] for k in range(8)] for i in r])
    print("  perfect choice for each single TWIN (as when searching on the brain that is then treated), minus everybody", ci(np.mean(s, (0, 2))))
    X = {}; pick = {}; nms = ("plain", "head start")
    for f in sorted(IN.glob("r*.pkl")):
        z = pickle.load(open(f, "rb")); p = names.index(z["id"]); oth = [i for i in r if i != p]; M = W[oth].mean(2); M = M - M.mean(1, keepdims=True); mu = M.mean(0); C = np.cov(M.T); C += np.eye(NG) * np.trace(C) / NG * .1      # 9 patients cannot span 25 settings: a little extra freedom for each setting
        for h in (0, 1):
            o = list(z["halves"][1 - h]); T = z["grid"][h * 4:][:4]; Y = [np.array([B.M.reward(x, GRID[k], H) for x, k in zip(q, i)]) for i, q in T]; I = [i.astype(int) for i, _ in T]; gain = G[p][:, o].mean(1)
            for m in CUT:
                q = [m // 4 + (k < m % 4) for k in range(4)]; Ic = [x[:k] for x, k in zip(I, q)]; Yc = [x[:k] for x, k in zip(Y, q)]; ii, yy = np.concatenate(Ic), np.concatenate([y - y.mean() if len(y) else y for y in Yc]); sd = np.std(np.concatenate([y - np.array([y[i == k].mean() for k in i]) for i, y in zip(I, Y)])) * np.sqrt(13.6 / 12.6)
                e = np.array([yy[ii == k].mean() if (ii == k).any() else -np.inf for k in range(NG)]) if m else np.r_[-np.inf, np.zeros(NG - 1)]; cho = dict(zip(nms, (int(e.argmax()) if m else None, int(posterior(mu, C, Ic, Yc, sd).argmax()))))
                for k, a in cho.items(): X.setdefault((k, m), {}).setdefault(z["id"], []).append((gain[1:].mean() if a is None else gain[a]) - gain[ev[p]]); pick.setdefault((k, m), []).append(a)
            X.setdefault("clinical", {}).setdefault(z["id"], []).append(gain[c] - gain[ev[p]])
    J = {k: np.array([np.mean(v[i]) for i in sorted(v)]) for k, v in X.items()}; print("\nLEARNING, minus everybody's setting (95% CI, patients better)"); print("clinical".ljust(16), ci(J["clinical"]))
    for m in CUT: print(f"{m:5d} trials", " | ".join(f"{k} {ci(J[k, m])}" for k in nms), "| head start minus plain", ci(J["head start", m] - J["plain", m]), "| differs from everybody", f"{np.mean([GRID[a]!=(180,1000) for a in pick['head start', m]]):.0%}")
if __name__ == "__main__": run() if sys.argv[1] == "run" else report(str(Path(sys.argv[2]).resolve()))
