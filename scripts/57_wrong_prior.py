"""The head start of 56 with a WRONG prior: the other patients' twins from before the response to DBS settings was refitted (60 Hz lowers beta, half the amplitude does
almost everything).  Is the short search still good when the prior does not describe the brain?   usage: 57_wrong_prior.py run CONTROLLER_DIR | report"""
import sys, pickle, importlib; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]; from multiprocessing import get_context
import numpy as np
S = importlib.import_module("56_short_search"); B, M, GRID, NG = S.B, S.M, S.GRID, S.NG; OUT = ROOT / "results/short_search/wrong_prior.pkl"
def run(cdir):
    sys.path.insert(0, cdir); import helpers as H; M.no_free_gap(H); W = {}; cost = [M.R31.cost(*a, H) for a in GRID]
    for f in sorted((ROOT / "results/mab_burst/twins").glob("*.pkl")): z = pickle.load(open(f, "rb")); W[z["id"]] = np.array([[M.reward(x, a, H) for a, x in zip(GRID, t)] for t in z["coarse"].mean(-1)])
    J, I = [], []
    for f in sorted(S.IN.glob("r*.pkl")):
        z = pickle.load(open(f, "rb")); D = pickle.load(open(S.IN / "twins" / f.name[3:], "rb"))["twins"]; X = np.concatenate([w for i, w in W.items() if i != z["id"]]); X = X - X.mean(1, keepdims=True)
        for i, h in enumerate(z["halves"]): k = h[z["learner"]]; J.append((D[k], X.mean(0), np.cov(X.T) + 1e-6 * np.eye(NG), cost, 3000 + 10 * z["rep"] + i)); I.append((f.name, i, X.mean(0).argmax(), k))
    with get_context("spawn").Pool(4) as pool:
        R = pool.map(S.thompson, J, chunksize=1); P = [r[0] for r in R] + [GRID[i[2]] for i in I]; pb = np.array(pool.map(B.score, [(j[0], *a, 12000 + s) for j, a in zip(J + J, P) for s in range(6)], chunksize=2)).reshape(2, -1, 6).mean(-1); w = [[M.reward(x, a, H) for x, a in zip(v, P[n * len(J):])] for n, v in enumerate(pb)]
    pickle.dump(dict(runs=I, pick=P, reward=np.array(w), trials=[r[1] for r in R]), open(OUT, "wb"))
def report():
    q = pickle.load(open(OUT, "rb")); X = {}
    for j, (f, i, _, _) in enumerate(q["runs"]):
        z = pickle.load(open(S.OUT / f, "rb")); e = z["ref"]["everybody"][i]
        for k, v in (("wrong prior, 200 trials", q["reward"][0][j]), ("wrong prior, no trials", q["reward"][1][j]), ("right prior, 200 trials", z["reward"][2, i]), ("controller short", z["reward"][0, i]), ("controller 1358", z["ref"]["controller 1358"][i]), ("clinical", z["ref"]["clinical"][i])): X.setdefault(k, {}).setdefault(z["id"], []).append(v - e)
    J = {k: np.array([np.mean(v[p]) for p in sorted(v)]) for k, v in X.items()}; b = np.random.default_rng(0).integers(0, 10, (5000, 10)); ci = lambda x: f"{x.mean():+.4f} [{np.percentile(x[b].mean(1),2.5):+.4f} {np.percentile(x[b].mean(1),97.5):+.4f}] {np.sum(x>1e-9)}/10"; w = J["wrong prior, 200 trials"]
    print("prior's own favourite", {GRID[i[2]] for i in q["runs"]}); [print(f"{k:24s} minus everybody {ci(v)} | wrong prior, 200 trials minus this {ci(w-v)}") for k, v in J.items()]
if __name__ == "__main__": run(str(Path(sys.argv[2]).resolve())) if sys.argv[1] == "run" else report()
