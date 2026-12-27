"""Is the controller's search strategy the weak point, or its amount of data?  Plain grid searches with exactly the controller's 1358 one-second trials on the
same 4 learning twins as in 39 (fluctuating), same reading (FIRST 0.95 s of each trial, brain never reset), same reward, scored like 39 on the other 4 twins.
  grid25 mixed   off + 24 settings, new random order every cycle (about 54 trials per setting)
  grid25 blocks  the same, but all of a twin's trials of one setting in a row
  grid50 mixed   the controller's own 50 settings (about 27 trials per setting)
and two readings of the controller's own trials of 39, no new trials: `ctrl global` = best mean over ALL its settings, not only its zoom square; `ctrl first` = best
mean of its first 1000 trials.  A setting's value is the mean over twins of its mean per twin.   usage: 40_equal_grid.py run CONTROLLER_DIR [rounds] | report"""
import sys, pickle, time, importlib; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]; from multiprocessing import get_context
import numpy as np
M, F37, F39 = (importlib.import_module(m) for m in ("35_run_team_mab", "37_few_settings", "39_few_fluct")); IN, OUT = ROOT / "results/mab_fluct", ROOT / "results/mab_grid"
G50 = [(f, a) for f in F37.FEW["freq_values"] for a in F37.FEW["curr_values"]]; PLAN = {"grid25 mixed": (F39.GRID, 1), "grid25 blocks": (F39.GRID, 0), "grid50 mixed": (G50, 1)}; NT = 1358
def order(n, trials, mixed, rng):
    """Setting index of every trial of one twin; counts per setting differ by at most 1."""
    c = np.concatenate([rng.permutation(n) for _ in range(-(-trials // n))])[:trials]; return c if mixed else np.concatenate([np.flatnonzero(np.arange(n) == i).repeat((c == i).sum()) for i in rng.permutation(n)])
def trials(a):
    """p_beta of consecutive 1-s trials on one continuous brain, read as the controller reads it."""
    from pdtwin.brain import Brain
    d, S, seed = a; m = d["reference"]; s = Brain(d).session(seed); s.step(2000, m); f = np.fft.fftfreq(950, 1e-3); b = (f >= 13) & (f <= 35)
    return np.array([np.abs(np.fft.fft(s.step(1000, m, float(x), float(y))["vgi"][:950].astype(float)))[b].sum() * 100 for x, y in S])
def best(A, P, I, H): return A[int(np.argmax([M.reward(np.mean([p[i == k].mean() for p, i in zip(P, I)]), a, H) for k, a in enumerate(A)]))]
def run(cdir, rounds=999):
    sys.path.insert(0, cdir); import helpers as H; M.no_free_gap(H); OUT.mkdir(parents=True, exist_ok=True)
    with get_context("spawn").Pool(4) as pool:
        for f in sorted(IN.glob("r*.pkl"))[:rounds]:
            g = OUT / f.name
            if g.exists(): continue
            t0 = time.time(); q = pickle.load(open(f, "rb")); n = f.name[3:]; D = pickle.load(open(IN / "twins" / n, "rb"))["twins"]; rep = q["rep"]; J, K = [], []
            for v, (nm, (A, mx)) in enumerate(PLAN.items()):
                for h in (0, 1):
                    for i, k in enumerate(q["halves"][h]):
                        nt = NT // 4 + (i < NT % 4); I = order(len(A), nt, mx, np.random.default_rng([rep, v, h, i])); K.append((nm, h, I)); J.append((D[k], [A[x] for x in I], 2000 + 10 * rep + h + 100 * i))      # the controller's brain seeds
            P = pool.map(trials, J, chunksize=1); C = {}; t1 = time.time()
            for nm, (A, _) in PLAN.items():
                for h in (0, 1): w = [i for i, k in enumerate(K) if k[:2] == (nm, h)]; assert sum(len(P[i]) for i in w) == NT; C[nm, h] = best(A, [P[i] for i in w], [K[i][2] for i in w], H)
            for h in (0, 1):
                r = q["runs"][h]; C["ctrl global", h] = (int(r["meta"]["best_global_freq"]), int(r["meta"]["best_global_curr"])); x = r["hist"][:1000]; C["ctrl first", h] = max(G50, key=lambda a: x[(x[:, 0] == a[0]) & (x[:, 1] == a[1]), 4].mean())
            S = {a: q["pb"][i] for i, a in enumerate(q["arms"])}; U = [a for a in sorted(set(C.values())) if a not in S]; T = pickle.load(open(ROOT / "results/ensembles" / n, "rb"))["twins"]; ns = q["pb"].shape[2]      # settings scored in 39 keep their score; same seeds for new ones
            if U: S.update(zip(U, np.array(pool.map(M.R31.pbm, [(d, *a, 12000 + 100 * rep + s, 15) for a in U for d in T for s in range(ns)], chunksize=2)).reshape(len(U), 8, ns)))
            W = {k: np.array([M.reward(p, a, H) for p in S[a].mean(-1)]) for k, a in C.items()}
            pickle.dump(dict(id=q["id"], rep=rep, choice=C, reward=W, trials=[(nm, h, I.astype(np.int8), p.astype(np.float32)) for (nm, h, I), p in zip(K, P)]), open(g, "wb")); print(rep, q["id"], C, f"{t1-t0:.0f}+{time.time()-t1:.0f}s", flush=True)
    print("DONE")
def report():
    X, N0 = {}, {}; F = sorted(OUT.glob("r*.pkl"))
    for f in F:
        z, q = pickle.load(open(f, "rb")), pickle.load(open(IN / f.name, "rb"))
        for h in (0, 1):
            o = list(q["halves"][1 - h]); R = {"controller": (q["arms"][h], q["reward"][h]), "coarse 2000 s": (q["arms"][4 + h], q["reward"][4 + h]), "everybody": (q["arms"][6], q["reward"][6]), "clinical": (q["arms"][7], q["reward"][7])}
            R.update({k: (z["choice"][k, h], z["reward"][k, h]) for k in [*PLAN, "ctrl global", "ctrl first"]})
            for k, (a, w) in R.items(): X.setdefault(k, {}).setdefault(z["id"], []).append((w[o] - q["reward"][9][o]).mean()); N0[k] = N0.get(k, 0) + (a[1] == 0)
    G = {k: np.array([np.mean(v[p]) for p in sorted(v)]) for k, v in X.items()}; n = len(G["controller"]); b = np.random.default_rng(0).integers(0, n, (5000, n)); ci = lambda x: f"{x.mean():+.4f} [{np.percentile(x[b].mean(1),2.5):+.4f} {np.percentile(x[b].mean(1),97.5):+.4f}] {np.sum(x>0):2d}/{n}"
    print(f"{len(F)} rounds, {n} patients.  Gain over off on unseen twins; differences with 95% CI and number of patients better"); [print(f"{k:14s} gain {v.mean():+.4f}  off chosen {N0[k]:2d}/{2*len(F)} | " + " | ".join(f"minus {r} {ci(v-G[r])}" for r in ("controller", "clinical", "everybody", "coarse 2000 s") if r != k)) for k, v in G.items()]
    for a, c in (("grid25 mixed", "grid25 blocks"), ("grid25 mixed", "grid50 mixed"), ("grid50 mixed", "ctrl global")): print(f"{a} - {c}: {ci(G[a]-G[c])}")
if __name__ == "__main__": run(str(Path(sys.argv[2]).resolve()), *map(int, sys.argv[3:4])) if sys.argv[1] == "run" else report()
