"""Search on the very brain that is then treated (as in a patient), instead of on other twins of the same patient (50).  Every twin's own ~340 recorded grid
trials of 47 (two rounds), cut after N trials; plain best mean against the head start from the OTHER patients' 72 twins (mean and covariance of their rewards).
Scored on that same twin with separate runs (no fluctuation).  Unit: patient.   usage: 52_same_brain.py CONTROLLER_DIR"""
import sys, pickle, importlib; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import numpy as np
P50 = importlib.import_module("50_prior_search"); B, GRID, NG = P50.B, P50.GRID, P50.NG; CUT = (0, 25, 50, 100, 200, 339)
sys.path.insert(0, sys.argv[1]); import helpers as H; B.M.no_free_gap(H); F = sorted(P50.OUT.glob("c2_*.pkl")); names = [f.stem[3:] for f in F]; n = len(F); Q = np.array([pickle.load(open(f, "rb")) for f in F]).mean(-1)
W = np.array([[[B.M.reward(x, a, H) for x in v] for v, a in zip(p, GRID)] for p in Q]); G = W - W[:, :1]; A = G.mean(2); c = GRID.index((130, 1000)); X = {}; low = {}
for f in sorted(P50.IN.glob("r*.pkl")):
    z = pickle.load(open(f, "rb")); p = names.index(z["id"]); oth = [i for i in range(n) if i != p]; ev = A[oth].mean(0).argmax(); M = W[oth].transpose(0, 2, 1).reshape(-1, NG); M = M - M.mean(1, keepdims=True); mu, C = M.mean(0), np.cov(M.T)
    for k, (I, q) in zip([k for h in z["halves"] for k in h], z["grid"]):
        I = I.astype(int); Y = np.array([B.M.reward(x, GRID[i], H) for x, i in zip(q, I)]); sd = np.sqrt(sum(((Y[I == i] - Y[I == i].mean())**2).sum() for i in range(NG)) / (len(I) - NG)); g = G[p, :, k]; X.setdefault("clinical", {}).setdefault(p, []).append(g[c] - g[ev])
        for m in CUT:
            i, y = I[:m], Y[:m]
            if m: X.setdefault(("plain", m), {}).setdefault(p, []).append(g[int(np.argmax([y[i == a].mean() if (i == a).any() else -9 for a in range(NG)]))] - g[ev])
            a = int(P50.posterior(mu, C, [i], [y], sd).argmax()); X.setdefault(("head start", m), {}).setdefault(p, []).append(g[a] - g[ev])
J = {k: np.array([np.mean(v[i]) for i in range(n)]) for k, v in X.items()}; b = np.random.default_rng(0).integers(0, n, (5000, n)); ci = lambda x: f"{x.mean():+.4f} [{np.percentile(x[b].mean(1),2.5):+.4f} {np.percentile(x[b].mean(1),97.5):+.4f}] {np.sum(x>1e-9)}/{n}"
print("Gain minus everybody's setting, same twin (95% CI, patients better)\nclinical", ci(J["clinical"]))
for m in CUT: print(f"{m:4d} trials", (f"plain {ci(J['plain', m])} | " if m else "") + f"head start {ci(J['head start', m])}", (f"| head start minus plain {ci(J['head start', m]-J['plain', m])}" if m else ""), f"| head start minus clinical {ci(J['head start', m]-J['clinical'])}")
