"""Is the controller limited by noise?  Same run as 35 (reward, twins, seeds, scoring, 1358 trials) but 50 settings x 20 repeats + 358 greedy trials instead of
1000 settings once + zoom.  Only its configuration changes.  Files have the format of 35, so 36_team_report.py results/mab_few also works.
usage: 37_few_settings.py run CONTROLLER_DIR | report"""
import sys, glob, pickle, time, importlib; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]; from multiprocessing import get_context
import numpy as np
M = importlib.import_module("35_run_team_mab"); OLD, OUT = ROOT / "results/mab_team", ROOT / "results/mab_few"
FEW = dict(freq_values=[55, 68, 83, 96, 109, 124, 137, 152, 165, 180], curr_values=[0, 510, 1020, 2041, 4082], initial_coverage_percent=100., random_reps=20, top_k_for_center=3, square_size=5, egreedy_steps=358)      # values from the controller's own grid
def run(cdir):
    OUT.mkdir(exist_ok=True); sys.path.insert(0, cdir); import helpers as H; M.no_free_gap(H)
    with get_context("spawn").Pool(4) as pool:
        for f in sorted(OLD.glob("*.pkl")):
            g = OUT / f.name
            if g.exists(): continue
            t0 = time.time(); q = pickle.load(open(f, "rb")); D = pickle.load(open(ROOT / "results/ensembles" / f.name[3:], "rb"))["twins"]; rep, hv = q["rep"], q["halves"]
            J = [([D[k] for k in h], 2000 + 10 * rep + i) for i, h in enumerate(hv)] + [(D[h[q["learner"]]], 2000 + 10 * rep + i) for i, h in enumerate(hv)]
            L = pool.map(M.learn, [(t, cdir, s, FEW) for t, s in J], chunksize=1); t1 = time.time(); arms = [(int(r["meta"]["best_square_freq"]), int(r["meta"]["best_square_curr"])) for r in L]
            U = sorted(set(arms)); ns = q["pb"].shape[2]; Q = np.array(pool.map(M.R31.pbm, [(d, *a, 12000 + 100 * rep + s, 15) for a in U for d in D for s in range(ns)], chunksize=2)).reshape(len(U), 8, ns)      # same scoring seeds as 35
            for i, a in enumerate(arms): q["pb"][i] = Q[U.index(a)]; q["reward"][i] = [M.reward(p, a, H) for p in q["pb"][i].mean(-1)]
            q["arms"] = arms + q["arms"][4:]; q["runs"] = L; q["overrides"] = FEW; pickle.dump(q, open(g, "wb")); print(rep, q["id"], arms, len(L[0]["hist"]), "trials", f"{t1-t0:.0f}+{time.time()-t1:.0f}s", flush=True)
    print("DONE")
def report():
    N = sorted(OUT.glob("*.pkl")); X = {}
    for f in N:
        for w, d in (("few", OUT), ("many", OLD)):
            z = pickle.load(open(d / f.name, "rb"))
            for j in range(4):
                o = list(z["halves"][1 - j % 2]); k = "team" if j < 2 else "single"; X.setdefault((w, k), {}).setdefault(z["id"], []).append((z["reward"][j, o] - z["reward"][9, o]).mean())
                h = z["runs"][j]["hist"]; s = (h[:, 0] == z["arms"][j][0]) & (h[:, 1] == z["arms"][j][1]); me = list(z["halves"][j % 2]) if j < 2 else [z["halves"][j % 2][z["learner"]]]; X.setdefault((w, k, "aux"), []).append((s.sum(), h[s, 4].mean() - z["reward"][j, me].mean()))
    G = {k: np.array([np.mean(v[p]) for p in sorted(v)]) for k, v in X.items() if len(k) == 2}; n = len(G["few", "team"]); b = np.random.default_rng(0).integers(0, n, (5000, n)); print(f"{len(N)} rounds, {n} patients")
    for k in ("team", "single"):
        x = G["few", k] - G["many", k]; print(f"{k:7s}few {G['few',k].mean():+.4f} many {G['many',k].mean():+.4f}  few - many {x.mean():+.4f} 95% CI [{np.percentile(x[b].mean(1),2.5):+.4f} {np.percentile(x[b].mean(1),97.5):+.4f}], better in {np.mean(x>0):.0%} |", *(f"{w}: trials of winner {np.median([a[0] for a in X[w,k,'aux']]):.0f}, optimism {np.mean([a[1] for a in X[w,k,'aux']]):+.4f};" for w in ("few", "many")))
if __name__ == "__main__": run(str(Path(sys.argv[2]).resolve())) if sys.argv[1] == "run" else report()
