"""39 and 40 again (controller with 50 settings x 20 repeats, and a plain 25-option grid, 1358 one-second trials each) on twins that also have realistic beta
BURSTS.  Every patient's 8 fluctuating twins of 39 get the bursts of the same donor patient (first twin: full fit; the others: its rhythm, own amplitude), then
new fluctuations and a coverage that keeps each twin's own DBS effect.  ALL settings are scored again on the bursty twins (bursts on, slow/fast state off).
usage: 44_bursty_mab.py run CONTROLLER_DIR | report"""
import sys, json, pickle, time, importlib; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]; from multiprocessing import get_context
import numpy as np
from pdtwin.brain import *
from pdtwin import brain as BR, bursts as BU
M, F37, F39, F40 = (importlib.import_module(m) for m in ("35_run_team_mab", "37_few_settings", "39_few_fluct", "40_equal_grid")); IN, OUT = ROOT / "results/mab_fluct", ROOT / "results/mab_burst"; GRID = F39.GRID
NAMES = ["team A", "team B", "single A", "single B", "grid A", "grid B", "coarse A", "coarse B", "everybody", "clinical", "low", "off"]
def score(a): d, f, amp, s = a; return float(Brain(d).simulate([(2, None, f, amp), (20, None, f, amp)], seed=s, drift=False)["p_beta"][2:].mean())
def scaled(d, amp, x0=0.): d = json.loads(json.dumps(d)); d["modes"]["off_sit"]["burst"].update(amp=amp, x0=x0); return d
def prepare(pool):
    pm = lambda f, J: pool.map(f, J, chunksize=1); (OUT / "twins").mkdir(parents=True, exist_ok=True)
    for f in sorted((IN / "twins").glob("*.pkl")):
        g = OUT / "twins" / f.name
        if g.exists(): continue
        t0 = time.time(); z = pickle.load(open(f, "rb")); c = pickle.load(open(ROOT / f"results/brains_burst/c1_{z['donor']}.pkl", "rb")); pbw = pickle.load(open(ROOT / f"results/brains/c1_{z['donor']}.pkl", "rb"))["train"]["off_rest"]["pbw"]; m = "off_sit"
        T = dict(c["train"]["off_rest"], hz=BU.peak(pickle.load(open(ROOT / f"results/brains_refined/{f.name}", "rb"))["train"][m]["S"], FREQ)); D = [json.loads(json.dumps(d)) for d in z["twins"]]; assert all(d["reference"] == m for d in D); own = [np.log(d["modes"][m]["p_beta"]) for d in D]
        N = [fit_bursts(D[0], {m: T}, pm)]; b = N[0]["modes"][m].get("burst")
        if b:
            for d in D[1:]: d["modes"][m].update(burst=dict(b)); d["modes"][m]["dyn"]["jitter"] = 0.
            A = b["amp"] * np.array([.5, .7, 1., 1.4, 2.]); R = pm(BR._burst, [(scaled(d, a, b["x0"]), m, 900 + s, 120, T["hz"]) for d in D[1:] for a in A for s in range(3)])
            for i, d in enumerate(D[1:]):
                r = [R[(i * 5 + j) * 3:][:3] for j in range(5)]; st = [{k: np.mean([x[0][k] for x in y], 0) for k in y[0][0]} for y in r]; j = int(np.argmin([BU.misfit(s, T) for s in st])); C = d["modes"][m]; q = lambda l: np.interp(l, C["curve_logpb"], C["curve_x"]); N.append(scaled(d, float(A[j]), float(np.clip(b["x0"] + .8 * (q(own[i + 1]) - q(np.mean([x[1] for x in r[j]]))), -.4, .4))))
        else: N += D[1:]
        N = [fit_fluctuations(d, {m: dict(pbw=pbw)}, pm) for d in N]; S = np.array(pm(score, [(d, *x, 9500 + s) for d in z["twins"] for x in ((130, 0), (130, 1000)) for s in range(8)])).reshape(8, 2, 8).mean(-1); N = [fit_coverage(d, [dict(mode=m, ratio=s[1] / s[0])], pm) for d, s in zip(N, S)]
        V = pm(BR._burst, [(d, m, 700 + s, 150, T["hz"]) for w in (z["twins"], N) for d in w for s in range(2)]); V = [v[0] for v in V]; Q = np.array(pm(F39.look, [(d, *x, 30000 + 100 * i + s) for i, d in enumerate(N) for x in GRID for s in range(2)])).reshape(8, len(GRID), 2)
        pickle.dump(dict(id=z["id"], twins=N, donor=z["donor"], coarse=Q, target=T, burst=dict(before=V[:16], after=V[16:])), open(g, "wb")); l = lambda w: np.round([np.mean([v[k] for v in w]) for k in ("long", "dur", "cv")], 2); print(z["id"], "burst", b and {k: round(v, 2) for k, v in b.items()}, "long/dur/cv donor", np.round([T[k] for k in ("long", "dur", "cv")], 2), "before", l(V[:16]), "after", l(V[16:]), "coverage", [(d["electrode"]["coverage"], n["electrode"]["coverage"]) for d, n in zip(z["twins"], N)], f"{time.time()-t0:.0f}s", flush=True)
def run(cdir):
    sys.path.insert(0, cdir); import helpers as H; M.no_free_gap(H)
    with get_context("spawn").Pool(4) as pool:
        prepare(pool); Z = {f.name: pickle.load(open(f, "rb")) for f in sorted((OUT / "twins").glob("*.pkl"))}; gr = lambda z, idx: np.array([M.reward(p, x, H) for p, x in zip(z["coarse"][list(idx)].mean((0, 2)), GRID)])
        for f in sorted(IN.glob("r*.pkl")):
            g = OUT / f.name
            if g.exists(): continue
            t0 = time.time(); q = pickle.load(open(f, "rb")); n = f.name[3:]; D = Z[n]["twins"]; rep, hv = q["rep"], q["halves"]
            J = [([D[k] for k in h], 2000 + 10 * rep + i) for i, h in enumerate(hv)] + [(D[h[q["learner"]]], 2000 + 10 * rep + i) for i, h in enumerate(hv)]
            L = pool.map(M.learn, [(t, cdir, s, F37.FEW) for t, s in J], chunksize=1); arms = [(int(r["meta"]["best_square_freq"]), int(r["meta"]["best_square_curr"])) for r in L]; t1 = time.time(); K, I = [], []
            for h in (0, 1):
                for i, k in enumerate(hv[h]): x = F40.order(len(GRID), F40.NT // 4 + (i < F40.NT % 4), 1, np.random.default_rng([rep, 0, h, i])); I.append(x); K.append((D[k], [GRID[y] for y in x], 2000 + 10 * rep + h + 100 * i))
            P = pool.map(F40.trials, K, chunksize=1); arms += [F40.best(GRID, P[h * 4:][:4], I[h * 4:][:4], H) for h in (0, 1)]; t2 = time.time()
            arms += [GRID[int(gr(Z[n], h).argmax())] for h in hv] + [GRID[int(np.mean([gr(z, range(8)) for m, z in Z.items() if m != n], 0).argmax())], (130, 1000), (130, 250), (130, 0)]
            sf = OUT / "twins" / (n[:-4] + ".scores"); S = pickle.load(open(sf, "rb")) if sf.exists() else {}; U = [a for a in sorted(set(arms)) if a not in S]      # one score per patient and setting
            R = np.array(pool.map(score, [(d, *a, 12000 + s) for a in U for d in D for s in range(6)], chunksize=2)).reshape(len(U), 8, 6); S.update(zip(U, R)); pickle.dump(S, open(sf, "wb"))
            pb = np.array([S[a] for a in arms]); W = np.array([[M.reward(x, a, H) for x in p.mean(-1)] for p, a in zip(pb, arms)]); pickle.dump(dict(id=q["id"], rep=rep, names=NAMES, halves=hv, learner=q["learner"], arms=arms, pb=pb, reward=W, runs=L, grid=[(i.astype(np.int8), p.astype(np.float32)) for i, p in zip(I, P)]), open(g, "wb"))
            print(rep, q["id"], arms[:9], f"{t1-t0:.0f}+{t2-t1:.0f}+{time.time()-t2:.0f}s", flush=True)
    print("DONE")
def report():
    X, PB, off, sd = {}, {}, {}, {"bursty": [], "fluct": []}; F = sorted(OUT.glob("r*.pkl"))
    for f in F:
        z, q, e = (pickle.load(open(d / f.name, "rb")) for d in (OUT, IN, ROOT / "results/mab_grid")); sd["bursty"].append(np.mean([v.std() for v in z["runs"][0]["hist"][:1000, 4].reshape(50, 20)])); sd["fluct"].append(np.mean([v.std() for v in q["runs"][0]["hist"][:1000, 4].reshape(50, 20)]))
        for i, nm in enumerate(NAMES[:9] + NAMES[9:11]):
            for h in ((i % 2,) if i < 8 else (0, 1)):
                o = list(z["halves"][1 - h]); k = nm.split()[0]; X.setdefault(("bursty", k), {}).setdefault(z["id"], []).append((z["reward"][i, o] - z["reward"][11, o]).mean()); PB.setdefault(k, []).append((z["pb"][i, o].mean(-1) / z["pb"][11, o].mean(-1)).mean()); off[k] = off.get(k, 0) + (z["arms"][i][1] == 0)
                old = e["reward"]["grid25 mixed", h] if k == "grid" else q["reward"][{"team": 0, "single": 2, "coarse": 4}[k] + h if i < 8 else {"everybody": 6, "clinical": 7, "low": 8}[k]]; X.setdefault(("fluct", k), {}).setdefault(z["id"], []).append((old[o] - q["reward"][9][o]).mean())
    G = {k: np.array([np.mean(v[p]) for p in sorted(v)]) for k, v in X.items()}; n = len(G["bursty", "team"]); b = np.random.default_rng(0).integers(0, n, (5000, n)); ci = lambda x: f"{x.mean():+.4f} [{np.percentile(x[b].mean(1),2.5):+.4f} {np.percentile(x[b].mean(1),97.5):+.4f}] {np.sum(x>0):2d}/{n}"
    print(f"{len(F)} rounds, {n} patients; SD of one trial's reward bursty {np.mean(sd['bursty']):.3f}, before {np.mean(sd['fluct']):.3f}.  Gain over off on unseen twins, 95% CI")
    for k in ("team", "single", "grid", "coarse", "everybody", "clinical", "low"):
        g = G["bursty", k]; print(f"{k:10s} bursty {ci(g)} (before {G['fluct', k].mean():+.4f}, change {ci(g-G['fluct', k])}) p_beta x{np.mean(PB[k]):.3f} off chosen {off[k]}"); [print(f"             minus {r:10s} bursty {ci(g-G['bursty', r])} | before {ci(G['fluct', k]-G['fluct', r])}") for r in ("clinical", "everybody", "team") if r != k and k not in ("clinical", "low")]
if __name__ == "__main__": run(str(Path(sys.argv[2]).resolve())) if sys.argv[1] == "run" else report()
