"""Calibrate stimulation coupling on real OFF/DBS pairs (zenodo 19371521, 30 hemispheres of 15 patients).
Stage `fit`: twin of every hemisphere from its OFF spectrum only.  Stage `dbs`: coverage x spread grid.
Stage `eval`: coverage chosen on half of the patients, tested on the others; plus per-patient coverage."""
import sys, pickle, re; sys.path.insert(0, ".")
from multiprocessing import get_context
import numpy as np
from pdtwin.twin import *; from pdtwin.model import stim_gains
B70 = BETA[:70]; AMP = 1000; COV = [.1, .2, .3, .4, .5, .6]; SPR = [0., .7]
def sim(a):
    p, amp, g, s, T = a; o = run(p, tmax=T, seed=s, freq=130, amp=amp, stim_gain=g); z = summarize(o); return z["S"][:70], z["cv"], z["pb"], o["rate"], summarize(o, "vsn")["pb"]
def tgt(x): S = x["OFF"] * K_HEALTHY / BETA.sum(); return dict(S=S, pb=S[B70].sum(), cv=.20)     # CV unknown: cohort median
if __name__ == "__main__":
    R = pickle.load(open("results/real_dbs_spectra.pkl", "rb")); real = np.array([x["DBS"][B70].mean() / x["OFF"][B70].mean() for x in R]); st = sys.argv[1]
    if st == "fit":
        import pdtwin.emulator as E
        em = E.jax.tree.map(E.jnp.array, pickle.load(open("results/emulator.pkl", "rb"))); rng = np.random.default_rng(0); C = [[] for _ in R]
        with get_context("spawn").Pool(4) as pool:
            for rd in range(3):
                J, own = [], []
                for i, x in enumerate(R):
                    t = tgt(x); v = np.r_[np.log(smooth(t["S"])), t["cv"]]; s0 = rng.uniform(.05, .95, (40, E.D))
                    if C[i]: s0[:12] = np.clip(np.array([sorted(C[i], key=lambda c: c[0])[0][1]] * 12) + rng.normal(0, .05, (12, E.D)), .01, .99)
                    u, _, _ = E.propose_j(em, v, None, s0, fix_med0=True, seed=rd * 100 + i)
                    for k in range(5): J.append((to_params(np.array(u[k], float)), 0, None, 100 * rd + k, 5500.)); own.append((i, np.array(u[k], float)))
                for (i, u), q in zip(own, pool.map(sim, J, chunksize=4)): C[i].append((float(loss_terms(dict(S=q[0], cv=q[1], pb=q[2]), q[3], tgt(R[i])).sum()), u))
            top = [sorted(c, key=lambda c: c[0])[:3] for c in C]
            q = pool.map(sim, [(to_params(u), 0, None, 900 + s, 5500.) for c in top for _, u in c for s in range(3)], chunksize=4); F = []
            for i, c in enumerate(top):
                L = []
                for k in range(3):
                    z = q[(i * 3 + k) * 3:(i * 3 + k) * 3 + 3]; m = [np.mean([a[j] for a in z], 0) for j in range(4)]; L.append((float(loss_terms(dict(S=m[0], cv=m[1], pb=m[2]), m[3], tgt(R[i])).sum()), m[2]))
                k = int(np.argmin([l[0] for l in L])); F.append(dict(id=R[i]["id"], params=to_params(c[k][1]), L=L[k][0], pb=L[k][1], tgt=tgt(R[i])["pb"]))
        pickle.dump(F, open("results/dbs_cohort_twins.pkl", "wb")); e = [100 * abs(np.log(f["pb"] / f["tgt"])) for f in F]; print("OFF p_beta error median", np.median(e).round(1), "max", np.max(e).round(1), "loss", np.median([f["L"] for f in F]).round(2))
    if st == "dbs":
        F = pickle.load(open("results/dbs_cohort_twins.pkl", "rb")); G = [(0, 0.)] + [(c, s) for s in SPR for c in COV] + [(1., 0.)]; S = range(3)
        J = [(f["params"], AMP if c else 0, stim_gains(c, s, seed=i), 4000 + k, 5500.) for i, f in enumerate(F) for c, s in G for k in S]
        with get_context("fork").Pool(4) as pool: Q = pool.map(sim, J, chunksize=8)
        A = np.array([[q[2], q[4]] for q in Q]).reshape(len(F), len(G), len(S), 2); np.savez("results/dbs_calibration.npz", ids=[f["id"] for f in F], grid=G, pb=A, real=real)
    if st == "eval":
        z = np.load("results/dbs_calibration.npz"); G = z["grid"]; r = z["pb"].mean(2); r = r[:, 1:] / r[:, :1]; G = G[1:]; real = z["real"]; pat = np.array([i.split("-")[0] for i in z["ids"]]); U = np.unique(pat)
        print("real", np.percentile(real, [25, 50, 75]).round(2))
        for j, g in enumerate(G): print(f"cover {g[0]:.1f} spread {g[1]:.1f} GPi", np.percentile(r[:, j, 0], [25, 50, 75]).round(2), "STN", np.percentile(r[:, j, 1], [25, 50, 75]).round(2))
        for n, o in enumerate(("GPi", "STN")):
            for s in SPR:
                J = [j for j, g in enumerate(G) if g[1] == s and g[0] < 1]; e, b, cs = [], [], []; rng = np.random.default_rng(0)
                for _ in range(200):
                    tr = np.isin(pat, rng.permutation(U)[:len(U) // 2]); c = J[int(np.argmin([abs(np.log(np.median(r[tr, j, n]) / np.median(real[tr]))) for j in J]))]; cs.append(G[c][0])
                    e.append(np.median(r[~tr, c, n]) - np.median(real[~tr])); b.append(np.median(abs(np.log(r[~tr, c, n] / real[~tr]))) - np.median(abs(np.log(np.median(real[tr]) / real[~tr]))))
                c = J[int(np.argmin([abs(np.log(np.median(r[:, j, n]) / np.median(real))) for j in J]))]
                best = np.abs(np.log(r[:, J, n] / real[:, None])).min(1)
                print(f"{o} spread {s}: held-out group error {np.median(np.abs(e)):.3f}; chosen coverage {np.unique(cs, return_counts=True)}; per-hemisphere r={np.corrcoef(r[:, c, n], real)[0,1]:.2f}, error minus constant guess {100*np.median(b):+.1f} pts; with own coverage median err {100*np.median(best):.1f}%")
