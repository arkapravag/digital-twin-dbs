"""Two changes tested together and apart: (1) no pulse-gap bonus at 0 uA, (2) learning across several twins of the patient at once.
The controller's files are untouched: (1) is a wrapper around helpers.count_max_consecutive_zeros at run time, (2) is fake_matlab.Team.
The patient's 8 twins are split in two halves of 4.  The controller learns on ONE twin of a half, or on all 4 in turn (same number of trials),
and its choice is scored on the 4 twins of the OTHER half, which it never saw.  usage: 35_run_team_mab.py CONTROLLER_DIR [repeats] [out dir] [patients]"""
import sys, glob, pickle, time, functools, importlib; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]; from multiprocessing import get_context
import numpy as np
R31 = importlib.import_module("31_run_mab"); HALF = ((0, 2, 4, 6), (1, 3, 5, 7)); OFF, CLIN, LOW = (130, 0), (130, 1000), (130, 250)
def no_free_gap(H):
    """0 uA has no pulses, so it gets the smallest pulse gap (normalised 0) instead of the largest (normalised 1)."""
    f = getattr(H, "_gap", None) or functools.lru_cache(None)(H.count_max_consecutive_zeros); H._gap = f; g = lambda tmax, freq, curr: f(tmax, freq, curr) if curr else 526; g.cache_info = f.cache_info; H.count_max_consecutive_zeros = g; return H
def learn(a):
    sys.path.insert(0, a[1]); import helpers; no_free_gap(helpers); return R31.learn(a)
def reward(pb, arm, H): return -.7 * (pb - 33178) / (234149 - 33178) + R31.cost(*arm, H)
def coarse(z, idx, H):
    """Mean reward over some twins of `off` and the 24 coarse settings, from the ensemble test's dose maps."""
    A = [OFF] + [(f, a) for f in z["freqs"] for a in z["amps"]]; P = np.concatenate([z["posture"][:, 0, 0].mean(-1)[:, None], z["dose"].mean(-1).reshape(8, -1)], 1)[list(idx)].mean(0); return A, np.array([reward(p, x, H) for p, x in zip(P, A)])
if __name__ == "__main__":
    cdir = str(Path(sys.argv[1]).resolve()); REP = int(sys.argv[2]) if len(sys.argv) > 2 else 2; OUT = Path(sys.argv[3] if len(sys.argv) > 3 else ROOT / "results/mab_team"); NP = int(sys.argv[4]) if len(sys.argv) > 4 else 99; OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, cdir); import helpers as H; no_free_gap(H); Z = {Path(f).name: pickle.load(open(f, "rb")) for f in sorted(glob.glob(str(ROOT / "results/ensembles/*.pkl")))}
    with get_context("spawn").Pool(4) as pool:
        for rep in range(REP):
            for name, z in list(Z.items())[:NP]:
                g = OUT / f"r{rep}_{name}"
                if g.exists(): continue
                t0 = time.time(); D = z["twins"]; J = [([D[k] for k in h], 2000 + 10 * rep + i) for i, h in enumerate(HALF)] + [(D[h[rep % 4]], 2000 + 10 * rep + i) for i, h in enumerate(HALF)]      # team A, team B, single A, single B
                L = pool.map(learn, [(t, cdir, s, {}) for t, s in J], chunksize=1); t1 = time.time(); arms = [(int(r["meta"]["best_square_freq"]), int(r["meta"]["best_square_curr"])) for r in L]
                for h in HALF: A, G = coarse(z, h, H); arms.append(A[int(G.argmax())])                                                                      # coarse search on the same 4 learning twins
                O = [coarse(q, range(8), H) for n, q in Z.items() if n != name]; arms += [O[0][0][int(np.mean([o[1] for o in O], 0).argmax())], CLIN, LOW, OFF]      # one setting for everybody, chosen on the OTHER patients
                U = sorted(set(arms)); ns, sec = 4, 15; Q = np.array(pool.map(R31.pbm, [(d, *a, 12000 + 100 * rep + s, sec) for a in U for d in D for s in range(ns)], chunksize=2)).reshape(len(U), 8, ns)
                P = np.array([Q[U.index(a)] for a in arms]); W = np.array([[reward(P[i, j].mean(), a, H) for j in range(8)] for i, a in enumerate(arms)])
                pickle.dump(dict(id=z["id"], rep=rep, names=["team A", "team B", "single A", "single B", "coarse A", "coarse B", "everybody", "clinical", "low", "off"], halves=HALF, learner=rep % 4, arms=arms, pb=P, reward=W, runs=L), open(g, "wb")); u = [W[i, list(HALF[1 - i % 2])].mean() - W[-1, list(HALF[1 - i % 2])].mean() for i in range(6)]
                print(rep, z["id"], arms[:7], "gain over off, unseen twins: team %.3f %.3f single %.3f %.3f coarse %.3f %.3f" % tuple(u), "everybody %.3f clinical %.3f low %.3f" % tuple((W[6:9] - W[-1]).mean(1)), f"{t1-t0:.0f}+{time.time()-t1:.0f}s", flush=True)
    print("DONE")
