"""Fit one twin per hemisphere (OFF and ON jointly, linked by `med`) with an actively refined emulator.

usage: 04_fit.py <tag> [--noise0] [--nomed] [--rounds R] [--smoke]
  --noise0  unmodified deterministic network (noise_sd = 0)
  --nomed   control: ON uses exactly the OFF parameters
Selection uses only the `fit` recording. `scripts/05_validate.py` does the held-out checks.
"""
import sys, glob, pickle, time; sys.path.insert(0, ".")
from multiprocessing import get_context
import numpy as np
from pdtwin.twin import *

def sim(a):
    u, m, med, seed, tmax = a
    p = to_params(u)
    if m is not None: p = apply_med(p, dict(zip(MNAMES, m)), med)
    o = run(p, tmax=tmax, seed=seed)
    if not o["ok"]: return None
    s = summarize(o); return s["S"][:70], s["cv"], o["rate"], s["pb"]

def main():
    from pdtwin import emulator as E
    tag = sys.argv[1]; n0, nm = "--noise0" in sys.argv, "--nomed" in sys.argv
    R = int(sys.argv[sys.argv.index("--rounds") + 1]) if "--rounds" in sys.argv else 6
    H = pickle.load(open("data/patients.pkl", "rb"))
    if "--smoke" in sys.argv: H = H[::8]
    tg = []
    for h in H:
        ref = h["rec"]["fit", "OFF"]; tg.append({s: target(h["rec"]["fit", s], ref) for s in ("OFF", "ON") if ("fit", s) in h["rec"]})
    vec = lambda t: np.concatenate([np.log(smooth(t["S"])), [t["cv"]]])
    files = sorted(glob.glob("results/bank_*.npz")); U, Y = E.pack_bank(files); w = np.ones(len(U)); nb = len(U)
    t0 = time.time(); em = E.train(U[:-512], Y[:-512]); p = np.array(E.predict(em, np.float32(U[-512:]))).mean(0)
    r2 = 1 - ((p - Y[-512:])**2).mean(0) / Y[-512:].var(0)
    print(f"bank {nb}  emulator held-out R2: spectrum {r2[:E.NB].mean():.3f} cv {r2[E.NB]:.2f} rates {r2[-3:].round(3)}  {time.time()-t0:.0f}s", flush=True)
    cand = [[] for _ in H]; rng = np.random.default_rng(0)
    def ls(y, t):   # same loss as the emulator's, on simulated output
        return float(E.loss1(y, t))
    pool = get_context("spawn").Pool(4)
    for rd in range(R):
        jobs, own = [], []
        for i, t in enumerate(tg):
            to, tn = vec(t["OFF"]), vec(t["ON"]) if "ON" in t else None
            l = np.array(E.jax.vmap(lambda y: E.loss1(y, to))(Y[:nb])); top = np.argsort(l)[:60]
            st = U[rng.choice(top, 20, replace=False)]
            if cand[i]:
                b = sorted(cand[i], key=lambda c: c["L"])[:4]; st[:8] = np.clip(np.array([c["u"] for c in b for _ in (0, 1)]) + rng.normal(0, .04, (8, E.D)), .01, .99)
            u, m, L = E.propose_j(em, to, tn, st, fix_noise0=n0, fix_med0=nm, seed=rd * 100 + i); u, m = np.array(u, float), np.array(m, float)
            pick = [0]                                      # diverse subset of the best optima
            for k in range(1, 20):
                if len(pick) < 6 and min(np.abs(u[k] - u[j]).max() for j in pick) > .08: pick.append(k)
            for k in pick:
                mm = MLO + m[k] * (MHI - MLO)
                for med in ((0, 1) if tn is not None else (0,)):
                    jobs.append((u[k], mm, med, int(rng.integers(1 << 30)), 5500.)); own.append((i, k, med, m[k]))
        res = pool.map(sim, jobs, chunksize=4); acc = {}
        for (i, k, med, m), j, r in zip(own, jobs, res):
            if r is None: continue
            y = E.outputs(r[0], r[1], r[2]); un = np.array(E.med_u(j[0], m, float(med)))
            U = np.vstack([U, un]); Y = np.vstack([Y, y]); w = np.append(w, 1.)
            acc.setdefault((i, k), dict(u=j[0], m=j[1], L=0.))["L"] += ls(y, vec(tg[i]["ON" if med else "OFF"]))
            acc[i, k][("on" if med else "off")] = r[3]
        for (i, k), c in acc.items(): cand[i].append(c)
        nn = len(U) - nb; w[nb:] = max(1, .35 * nb / nn)     # new points get ~25 % of the training mass
        em = E.train(U, Y, w, steps=2000, init_w=em["W"], lr=1e-3) if rd < R - 1 else em
        b = np.array([min(c["L"] for c in cc) for cc in cand])
        print(f"round {rd}  sims {len(jobs)}  best loss median {np.median(b):.2f} max {b.max():.2f}  {time.time()-t0:.0f}s", flush=True)
    # re-simulate the shortlist with several seeds, choose on the averaged summaries
    jobs, own = [], []
    for i, cc in enumerate(cand):
        for k, c in enumerate(sorted(cc, key=lambda c: c["L"])[:4]):
            for med in ((0, 1) if "ON" in tg[i] else (0,)):
                for s in range(3): jobs.append((c["u"], c["m"], med, 10_000 + s, 8500.)); own.append((i, k, med))
    res = pool.map(sim, jobs, chunksize=4); G = {}
    for o, r in zip(own, res): G.setdefault(o, []).append(r)
    out = []
    for i, cc in enumerate(cand):
        best = None
        for k, c in enumerate(sorted(cc, key=lambda c: c["L"])[:4]):
            L = .15 * float(np.sum((c["m"] / .5)**2)); d = {}
            for med in ((0, 1) if "ON" in tg[i] else (0,)):
                r = G[i, k, med]
                if any(q is None for q in r): L = 1e9; break
                S, cv, rt = np.mean([q[0] for q in r], 0), np.mean([q[1] for q in r]), np.mean([q[2] for q in r], 0)
                st = "ON" if med else "OFF"; L += ls(E.outputs(S, cv, rt), vec(tg[i][st])); d[st] = dict(S=S, cv=cv, rate=rt, pb=float(np.mean([q[3] for q in r])))
            if best is None or L < best["L"]: best = dict(id=H[i]["id"], u=c["u"], m=c["m"], L=L, sim=d)
        best["params"], best["med"] = to_params(best["u"]), dict(zip(MNAMES, best["m"])); out.append(best)
    pickle.dump(dict(fits=out, em=E.jax.tree.map(np.array, em), args=sys.argv), open(f"results/fit_{tag}.pkl", "wb"))
    e = np.array([[np.log(b["sim"][s]["pb"] / t[s]["pb"]) if s in t else np.nan for s in ("OFF", "ON")] for b, t in zip(out, tg)])
    print(f"DONE {tag}: |p_beta error| median OFF {100*np.nanmedian(abs(e[:,0])):.1f}% ON {100*np.nanmedian(abs(e[:,1])):.1f}%  max {100*np.nanmax(abs(e)):.0f}%  loss median {np.median([b['L'] for b in out]):.2f}  {time.time()-t0:.0f}s", flush=True)
if __name__ == "__main__": main()
