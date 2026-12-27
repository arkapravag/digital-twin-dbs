"""37 again (50 settings x 20 repeats, 1358 trials), but on twins whose beta FLUCTUATES like a real patient's.  The DBS cohort has no recordings over time,
so every patient's 8 twins get the fluctuation of one randomly drawn patient of cohort 1 (OFF rest; fit_fluctuations).  The coarse search and the one setting for
everybody are chosen again on the fluctuating twins with the same amount of data as before.  Choices are scored without fluctuation (the true mean effect, less noise),
so clinical, low dose and off are the same numbers as in 35.  Files have the format of 35.
usage: 39_few_fluct.py run CONTROLLER_DIR | report"""
import sys, glob, json, pickle, time, importlib; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]; from multiprocessing import get_context
import numpy as np
from pdtwin.brain import *
M, F37 = importlib.import_module("35_run_team_mab"), importlib.import_module("37_few_settings"); OLD, STEADY, OUT = ROOT / "results/mab_team", ROOT / "results/mab_few", ROOT / "results/mab_fluct"; GRID = [(130, 0)] + [(f, a) for f in (55, 90, 130, 180) for a in (250, 500, 1000, 2000, 3500, 5000)]
def look(a): d, f, amp, s = a; return float(Brain(d).simulate([(10, None, f, amp)], seed=s)["p_beta"].mean())
def prepare(pool):
    """Twins with fluctuation + their coarse dose maps, one file per patient."""
    C1 = sorted(glob.glob(str(ROOT / "results/brains/c1_*.pkl"))); E = sorted(glob.glob(str(ROOT / "results/ensembles/*.pkl"))); who = np.random.default_rng(0).permutation(len(C1))[:len(E)]; pm = lambda f, J: pool.map(f, J, chunksize=1); (OUT / "twins").mkdir(parents=True, exist_ok=True)
    for f, k in zip(E, who):
        g = OUT / "twins" / Path(f).name
        if g.exists(): continue
        t0 = time.time(); z = pickle.load(open(f, "rb")); c = pickle.load(open(C1[k], "rb")); D = []
        for i, d in enumerate(z["twins"]):
            d = json.loads(json.dumps(d)); r = d["reference"]; d["modes"][r]["dyn"] = dict(c["twin"]["modes"]["off_rest"]["dyn"]); D.append(fit_fluctuations(d, {r: dict(pbw=c["train"]["off_rest"]["pbw"])}, pm))
        Q = np.array(pm(look, [(d, *x, 30000 + 100 * i + s) for i, d in enumerate(D) for x in GRID for s in range(2)])).reshape(8, len(GRID), 2)
        pickle.dump(dict(id=z["id"], twins=D, donor=c["id"], coarse=Q), open(g, "wb")); print(z["id"], "fluctuation (slow, fast) per twin", [(round(d["modes"][d["reference"]]["dyn"]["sd"], 2), round(d["modes"][d["reference"]]["dyn"]["jitter"], 2)) for d in D], f"{time.time()-t0:.0f}s", flush=True)
def run(cdir):
    sys.path.insert(0, cdir); import helpers as H; M.no_free_gap(H)
    with get_context("spawn").Pool(4) as pool:
        prepare(pool); Z = {f.name: pickle.load(open(f, "rb")) for f in sorted((OUT / "twins").glob("*.pkl"))}; gr = lambda z, idx: np.array([M.reward(p, x, H) for p, x in zip(z["coarse"][list(idx)].mean((0, 2)), GRID)])
        for f in sorted(OLD.glob("*.pkl")):
            g = OUT / f.name
            if g.exists(): continue
            t0 = time.time(); q = pickle.load(open(f, "rb")); n = f.name[3:]; D = Z[n]["twins"]; rep, hv = q["rep"], q["halves"]
            J = [([D[k] for k in h], 2000 + 10 * rep + i) for i, h in enumerate(hv)] + [(D[h[q["learner"]]], 2000 + 10 * rep + i) for i, h in enumerate(hv)]
            L = pool.map(M.learn, [(t, cdir, s, F37.FEW) for t, s in J], chunksize=1); t1 = time.time(); arms = [(int(r["meta"]["best_square_freq"]), int(r["meta"]["best_square_curr"])) for r in L]
            arms += [GRID[int(gr(Z[n], h).argmax())] for h in hv] + [GRID[int(np.mean([gr(z, range(8)) for m, z in Z.items() if m != n], 0).argmax())]]
            S = pickle.load(open(ROOT / "results/ensembles" / n, "rb"))["twins"]; U = sorted(set(arms)); ns = q["pb"].shape[2]; Q = np.array(pool.map(M.R31.pbm, [(d, *a, 12000 + 100 * rep + s, 15) for a in U for d in S for s in range(ns)], chunksize=2)).reshape(len(U), 8, ns)
            for i, a in enumerate(arms): q["pb"][i] = Q[U.index(a)]; q["reward"][i] = [M.reward(p, a, H) for p in q["pb"][i].mean(-1)]
            q["arms"] = arms + q["arms"][7:]; q["runs"] = L; q["overrides"] = F37.FEW; pickle.dump(q, open(g, "wb")); print(rep, q["id"], arms, f"{t1-t0:.0f}+{time.time()-t1:.0f}s", flush=True)
    print("DONE")
def report():
    G = {}
    for f in sorted(OUT.glob("r*.pkl")):
        for w, d in (("fluct", OUT), ("steady", STEADY)):
            z = pickle.load(open(d / f.name, "rb"))
            for j in range(4): o = list(z["halves"][1 - j % 2]); h = z["runs"][j]["hist"]; G.setdefault((w, "team" if j < 2 else "single"), {}).setdefault(z["id"], []).append(((z["reward"][j, o] - z["reward"][9, o]).mean(), np.mean([v.std() for v in h[:1000, 4].reshape(50, 20)])))
    for k in ("team", "single"):
        a, b = (np.array([np.mean(v, 0) for _, v in sorted(G[w, k].items())]) for w in ("fluct", "steady")); x = a[:, 0] - b[:, 0]; i = np.random.default_rng(0).integers(0, len(x), (5000, len(x)))
        print(f"{k:7s}gain over off: fluctuating {a[:,0].mean():+.4f}, steady {b[:,0].mean():+.4f}, difference {x.mean():+.4f} 95% CI [{np.percentile(x[i].mean(1),2.5):+.4f} {np.percentile(x[i].mean(1),97.5):+.4f}] | SD of one trial {a[:,1].mean():.3f} vs {b[:,1].mean():.3f}")
if __name__ == "__main__": run(str(Path(sys.argv[2]).resolve())) if sys.argv[1] == "run" else report()
