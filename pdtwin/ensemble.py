"""Several plausible twins of ONE patient.  Many circuits explain the same recordings; a controller should work on all of them.
Members differ in wiring, circuit and electrode, and all reproduce the patient's p_beta, beta spectrum and measured DBS effect."""
import json
import numpy as np
from .brain import *
from .brain import _sim, _avg
XE = np.array([-.5, -.2, 0, .2, .5]); COVS = (.1, .25, .4, .6, .9)
POP_RATIOS = (.60, .75, .83, .88, .92, .97, 1.03)        # spread of p_beta(DBS)/p_beta(none) over real hemispheres (seated, zenodo 19371521)

def candidates(T, em, pmap, wirings=3, rounds=2, per_round=8, seed=0):
    """Circuits with a shift per mode for several wirings, each scored in the real model on seeds not used to propose it."""
    from . import modefit as M
    names = list(T); n = len(names); Y = np.zeros((M.MAXM, M.NB + 1)); w = np.zeros(M.MAXM); w[:n] = 1
    for i, k in enumerate(names): Y[i] = np.r_[np.log(smooth(T[k]["S"])), T[k]["cv"]]
    Y[n:] = Y[0]; rng = np.random.default_rng(seed); A = []
    def score(C, ns, s0):
        R = pmap(_sim, [(c["um"][i], c["r"], None, s0 + s, 5500., 0, 0) for c in C for i in range(n) for s in range(ns)])
        for j, c in enumerate(C):
            Z = [_avg(R[(j * n + i) * ns:(j * n + i + 1) * ns]) for i in range(n)]
            c["L"] = 1e9 if any(z is None for z in Z) else float(sum(loss_terms(dict(S=z[0], pb=z[1], cv=z[2]), z[3], T[k]).sum() for z, k in zip(Z, names)) + .2 * ((c["um"] - c["um"][0])**2).sum() / .01) / n
        return C
    for rd in range(rounds):
        new = []
        for v in range(wirings):
            r = 2 * np.random.default_rng(1000 + v).standard_normal(10); st = rng.uniform(.05, .95, (24, M.D)); old = sorted((c for c in A if c["v"] == v), key=lambda c: c["L"])[:3]
            if old: st[:6] = np.clip(np.array([c["um"][0] for c in old for _ in range(2)]) + rng.normal(0, .1, (6, M.D)), .01, .99)
            u, d, _ = M.propose_j(em, Y, w, st, lam=.2, seed=seed * 100 + rd * 10 + v); u, d = np.array(u, float), np.array(d, float); k0 = len(new)
            for k in range(len(u)):
                if len(new) - k0 < per_round and all(np.abs(u[k] - c["um"][0]).max() > .12 for c in new[k0:]): new.append(dict(um=np.clip(u[k] + d[k, :n], 0, 1), r=r, v=v))
        A += score(new, 2, 100 * rd + 1)
    return sorted(score(sorted(A, key=lambda c: c["L"])[:16], 4, 901), key=lambda c: c["L"])

def choose(C, k, slack=2.):
    """Best circuit first, then the most different ones whose loss is within `slack` of it (different wiring counts as different)."""
    ok = [c for c in C if c["L"] < C[0]["L"] + slack]; S = [ok.pop(0)]; f = lambda c: np.r_[c["um"][0], .5 * (c["v"] == 0), .5 * (c["v"] == 1), .5 * (c["v"] == 2)]
    while ok and len(S) < k: j = int(np.argmax([min(np.linalg.norm(f(c) - f(s)) for s in S) for c in ok])); S.append(ok.pop(j))
    return S

def _curves(S, T, em, pmap, seed0=2000, ns=4):
    from . import modefit as M
    names = list(T); n = len(names); AX = []
    for c in S:
        a = [np.array(M.axis(em, M.jnp.array(c["um"][i], M.jnp.float32)), float) for i in range(n)]; AX.append([x * min(1, .5 / max(np.abs(x).max() * .5, 1e-9)) for x in a])
    R = pmap(_sim, [(np.clip(c["um"][i] + x * AX[j][i], 0, 1), c["r"], None, seed0 + 50 * j + s, 5500., 0, 0) for j, c in enumerate(S) for i in range(n) for x in XE for s in range(ns)])
    R = np.array([np.nan if z is None else z[1] for z in R]).reshape(len(S), n, len(XE), ns).mean(-1); X = np.linspace(-.5, .5, 51); out = []
    for j, c in enumerate(S):
        U, md = [], {}
        for i, k in enumerate(names):
            ok = np.isfinite(R[j, i]); y = np.maximum.accumulate(np.polyval(np.polyfit(XE[ok], np.log(R[j, i][ok]), 2), X)) + 1e-6 * np.arange(51); x0 = float(np.interp(np.log(T[k]["pb"]), y, X)); U.append(np.clip(c["um"][i] + x0 * AX[j][i], 0, 1))
            md[k] = dict(axis=AX[j][i].tolist(), curve_x=(X - x0).round(4).tolist(), curve_logpb=y.round(5).tolist(), dyn=T[k].get("dyn", dict(sd=0., rho=.5)), p_beta=T[k]["pb"])
        for i, k in enumerate(names): md[k]["shift"] = (U[i] - U[0]).tolist()
        out.append(dict(version=2, reference=names[0], u=U[0].tolist(), param_names=NAMES, wiring=c["r"].tolist(), modes=md, loss_per_mode=c["L"], k_healthy=K_HEALTHY, electrode=dict(coverage=0., spread=SPREAD, position=0)))
    return out

def _electrodes(D, dbs, pmap, positions=5, keep=4, seed0=7000):
    """Electrode of every member at once.  dbs[j]: list of measured DBS conditions for member j (S/S0 optional: without them only the ratio counts)."""
    def score(E, seeds):                                                      # E[j] = [(position, coverage)...]
        n = len(seeds); J, ix = [], []; mu = lambda d, x: np.array(d["u"]) + d["modes"][x["mode"]]["shift"]
        for j, d in enumerate(D):
            for x in dbs[j]:
                for e in [None] + E[j]: ix.append(len(J)); J += [(mu(d, x), np.array(d["wiring"]), None if e is None else stim_gains(e[1], SPREAD, e[0]), s + 100 * j, 5500., *((0, 0) if e is None else (x["freq"], x["amp"]))) for s in seeds]
        R = pmap(_sim, J); it = iter(ix); out = []
        for j in range(len(D)):
            L = np.zeros(len(E[j])); q = np.zeros((len(dbs[j]), len(E[j])))
            for m, x in enumerate(dbs[j]):
                b = _avg(R[(i := next(it)):i + n])
                for e in range(len(E[j])):
                    a = _avg(R[(i := next(it)):i + n])
                    if a is None or b is None: L[e] = 1e9; continue
                    q[m, e] = np.log(a[1] / b[1]); L[e] += ((q[m, e] - np.log(x["ratio"])) / .05)**2
                    if "S" in x: z = change(a[0], b[0]) - change(x["S"], x["S0"]); L[e] += np.mean((z - z.mean())**2) / .15**2
            out.append((L, q))
        return out
    E = [[(p, c) for p in range(positions if "S" in dbs[j][0] else 2) for c in COVS] for j in range(len(D))]; R = score(E, range(seed0, seed0 + 2)); F = []
    for j in range(len(D)): F.append(sorted({(E[j][i][0], round(max(.03, E[j][i][1] * h), 3)) for i in np.argsort(R[j][0])[:keep] for h in (.75, 1, 1.25) if E[j][i][1] * h <= 1}))
    for d, x, f, (L, q) in zip(D, dbs, F, score(F, range(seed0 + 50, seed0 + 56))):
        i = int(np.argmin(L)); d["electrode"].update(position=int(f[i][0]), coverage=float(f[i][1]), misfit=float(L[i]), effect=np.exp(q[:, i]).round(3).tolist(), target=[y["ratio"] for y in x])
    return D

def fit_ensemble(targets, em, pmap, dbs=(), size=8, extra=2, seed=0, log=lambda *a: None):
    """List of twins (each usable with Brain), most typical first is NOT implied: treat them as equally plausible.
    Without a DBS recording the members are given different DBS effects, spread as in real patients."""
    C = candidates(targets, em, pmap, seed=seed); S = choose(C, size + extra); log(f"  {len(S)} circuits, loss per mode {S[0]['L']:.1f} (best) to {max(c['L'] for c in S):.1f}")
    D = _curves(S, targets, em, pmap); f = dict(freq=DBS_FREQ, amp=DBS_AMP)
    if dbs: X = [[{**f, **x} for x in dbs]] * len(D)
    else: q = np.random.default_rng(seed).permutation(np.interp(np.linspace(0, len(POP_RATIOS) - 1, len(D)), range(len(POP_RATIOS)), POP_RATIOS)); X = [[dict(mode=list(targets)[0], ratio=float(r), **f)] for r in q]
    D = _electrodes(D, X, pmap); D = sorted(D, key=lambda d: d["electrode"]["misfit"] + d["loss_per_mode"])[:size]
    for d in D: d["electrode"]["source"] = "patient DBS recording" if dbs else "population spread (no DBS recording given)"
    log("  DBS effect of members: " + " ".join(f"{d['electrode']['effect'][0]:.2f}" for d in D) + (f"  (patient {X[0][0]['ratio']:.2f})" if dbs else "")); return D
