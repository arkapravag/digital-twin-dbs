"""A short search (200 one-second trials instead of 1358) on the brain that is then treated.  Three ways, each on the twin the single-twin controller of 47 learned on:
  controller short   unmodified controller, its 50 settings x 3, then 50 greedy trials
  controller narrow  unmodified controller, given only 15 settings around where OTHER patients did well (124-180 Hz, 510-2041 uA) x 8, then 80 greedy trials
  head start         25 grid settings; prior = mean and covariance of the other patients' 72 twins (50); every trial goes to the best setting of one random
                     draw from the current belief (Thompson sampling); choice = highest expected reward
Scored on the same twin, separate runs, same seeds as 47, whose 1358-trial controller, clinical and everybody's setting are the references.
usage: 56_short_search.py run CONTROLLER_DIR | report      (TWINS=swings in the environment: the twins of 62)
AFTER=5 (with TWINS=swings): twins whose DBS effect fades with this time constant (s) after DBS stops (63), so that a one-second trial also feels the setting before.
  Arms: controller 1358 (all its trials), controller short, head start, and "head start, hold 5 s" = every setting held 5 s, the first 2 s ignored, 40 settings in the same 200 s."""
import sys, os, pickle, time, importlib; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]; from multiprocessing import get_context
import numpy as np
B = importlib.import_module("44_bursty_mab"); M = B.M; IN, PR, OUT = (ROOT / "results" / x for x in (("mab_swings", "prior_search", "short_search_swings") if os.environ.get("TWINS") == "swings" else ("mab_response", "prior_search", "short_search"))); GRID = B.GRID; NG = len(GRID); N = 200; SD = .11
SHORT = dict(B.F37.FEW, random_reps=3, egreedy_steps=50); NARROW = dict(B.F37.FEW, freq_values=[124, 137, 152, 165, 180], curr_values=[510, 1020, 2041], random_reps=8, egreedy_steps=80, square_size=3); ARMS = ("controller short", "controller narrow", "head start"); TAU = os.environ.get("AFTER")
if TAU: C = importlib.import_module("63_switch_course"); OUT = ROOT / f"results/short_search_after{TAU}"; ARMS = ("controller 1358, after-effect", "controller short", "head start", "head start, hold 5 s")
def thompson(a):
    d, mu, C, cost, seed, hold, skip = a; from pdtwin.brain import Brain
    m = d["reference"]; s = Brain(d).session(seed); s.step(2000, m); f = np.fft.fftfreq(950, 1e-3); b = (f >= 13) & (f <= 35); rng = np.random.default_rng(seed); P = np.zeros((NG + 1, NG + 1)); P[:NG, :NG] = np.linalg.inv(C); P[NG, NG] = 1e-2; r = P @ np.r_[mu, 0.]; H = []      # last entry: the twin's own offset
    for _ in range(N // hold):
        S = np.linalg.inv(P); S = (S + S.T) / 2; k = int(rng.multivariate_normal(S @ r, S, method="cholesky")[:NG].argmax()); x, y = GRID[k]; q = [np.abs(np.fft.fft(s.step(1000, m, float(x), float(y))["vgi"][:950].astype(float)))[b].sum() * 100 for _ in range(hold)][skip:]; pb = np.mean(q)
        w = -.7 * (pb - 33178) / (234149 - 33178) + cost[k]; u = np.zeros(NG + 1); u[[k, NG]] = 1; P += np.outer(u, u) * len(q) / SD**2; r += u * w * len(q) / SD**2; H.append((k, w))
    return GRID[int(np.linalg.solve(P, r)[:NG].argmax())], H
def run(cdir):
    sys.path.insert(0, cdir); import helpers as H; M.no_free_gap(H); OUT.mkdir(exist_ok=True); F = sorted(PR.glob("c2_*.pkl")); W = {f.stem[3:]: np.array([[M.reward(x, a, H) for x in v] for v, a in zip(pickle.load(open(f, "rb")).mean(-1), GRID)]) for f in F}; cost = [M.R31.cost(*a, H) for a in GRID]
    with get_context("spawn").Pool(4) as pool:
        for f in sorted(IN.glob("r*.pkl")):
            g = OUT / f.name
            if g.exists(): continue
            t0 = time.time(); z = pickle.load(open(f, "rb")); D = pickle.load(open(IN / "twins" / f.name[3:], "rb"))["twins"]; X = np.concatenate([w.T for i, w in W.items() if i != z["id"]]); X = X - X.mean(1, keepdims=True); mu, Cv = X.mean(0), np.cov(X.T) + 1e-6 * np.eye(NG); K = [h[z["learner"]] for h in z["halves"]]; DL = {k: C.with_after(D[k], f.name[3:-4], k, float(TAU)) for k in K} if TAU else D
            A = [pool.apply_async(M.learn, ((DL[k], cdir, 3000 + 10 * z["rep"] + i, o),)) for o in ((B.F37.FEW, SHORT) if TAU else (SHORT, NARROW)) for i, k in enumerate(K)] + [pool.apply_async(thompson, ((DL[k], mu, Cv, cost, 3000 + 10 * z["rep"] + i, *h),)) for h in (((1, 0), (5, 2)) if TAU else ((1, 0),)) for i, k in enumerate(K)]; A = [a.get() for a in A]
            pick = [(int(r["meta"]["best_square_freq"]), int(r["meta"]["best_square_curr"])) if isinstance(r, dict) else r[0] for r in A]; assert all(len(r["hist"]) == N for r in A[2 if TAU else 0:4])
            na = len(ARMS); pb = np.array(pool.map(B.score, [(D[K[j % 2]], *a, 12000 + s) for j, a in enumerate(pick) for s in range(6)], chunksize=1)).reshape(2 * na, 6).mean(1); w = np.array([M.reward(p, a, H) for p, a in zip(pb, pick)]).reshape(na, 2); ref = {n: [float(z["reward"][i + (j if n == "controller 1358" else 0), k]) for j, k in enumerate(K)] for n, i in (("controller 1358", 2), ("everybody", 8), ("clinical", 9))}
            pickle.dump(dict(id=z["id"], rep=z["rep"], pick=pick, reward=w, ref=ref, trials=[r["hist"] if isinstance(r, dict) else r[1] for r in A]), open(g, "wb")); print(f.stem, pick, f"{time.time()-t0:.0f}s", flush=True)
    print("DONE")
def report():
    X, PK = {}, {}
    for f in sorted(OUT.glob("r*.pkl")):
        z = pickle.load(open(f, "rb")); e = np.array(z["ref"]["everybody"])
        for i, a in enumerate(ARMS): X.setdefault(a, {}).setdefault(z["id"], []).append((z["reward"][i] - e).mean()); PK.setdefault(a, []).extend(z["pick"][2 * i:2 * i + 2])
        for a in ("controller 1358", "clinical"): X.setdefault(a, {}).setdefault(z["id"], []).append((np.array(z["ref"][a]) - e).mean())
    J = {k: np.array([np.mean(v[p]) for p in sorted(v)]) for k, v in X.items()}; n = len(J["clinical"]); b = np.random.default_rng(0).integers(0, n, (5000, n)); ci = lambda x: f"{x.mean():+.4f} [{np.percentile(x[b].mean(1),2.5):+.4f} {np.percentile(x[b].mean(1),97.5):+.4f}] {np.sum(x>1e-9)}/{n}"; print(n, "patients; same twin; reward differences, 95% CI, patients better")
    for k, v in J.items(): print(f"{k:18s} minus everybody {ci(v)} | minus clinical {ci(v-J['clinical'])} | minus controller 1358 {ci(v-J['controller 1358'])}" + (f" | off {np.mean([a[1]==0 for a in PK[k]]):.0%}, median {np.median(PK[k], 0)}" if k in PK else ""))
    if TAU: print("hold 5 s minus 1 s", ci(J[ARMS[3]] - J[ARMS[2]]), "| after-effect minus none: controller 1358", ci(J[ARMS[0]] - J["controller 1358"])); return
    print("head start minus controller short", ci(J["head start"] - J["controller short"]), "| narrow minus short", ci(J["controller narrow"] - J["controller short"]), "| head start minus narrow", ci(J["head start"] - J["controller narrow"]))
if __name__ == "__main__": run(str(Path(sys.argv[2]).resolve())) if sys.argv[1] == "run" else report()
