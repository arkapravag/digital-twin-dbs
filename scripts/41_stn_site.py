"""Patients are recorded in STN, but the twins' GPi voltage was matched to them.  Does matching the twin's STN voltage predict the patient better?
Same recordings, procedure and held-out tests as 22 + 24 (cohort 2: DBS fitted seated, tested standing and walking; cohort 1: second halves, later rest,
moving ON), only the matched signal differs.  `sim` holds both signals of every run.
usage: 41_stn_site.py emulator | fit [c1|c2 [how many]] | reread | report"""
import sys, pickle, time, glob, importlib; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]; from multiprocessing import get_context
import numpy as np
from pdtwin.brain import *
V = importlib.import_module("22_validate_brains"); OUT, OUTG, S0 = ROOT / "results/brains_stn", ROOT / "results/brains_gpi_reread", "vsn"
def play(a):
    d, sch, seed, drift = a; o = Brain(d).simulate(sch, seed=seed, drift=drift); n = len(o["p_beta"]); r = {}
    for k in ("vgi", "vsn"): w = o[k].astype(float).reshape(n, -1)[:, -NW:]; A = np.abs(np.fft.rfft(w - w.mean(1, keepdims=True)))[:, :70] * 100; r[k] = (A[:, BETA[:70]].sum(1), A.mean(0))
    return r
def tests2(d): return [(d, [(20, f"off_{q}", *((130, 1000) if m == "dbs" else (0, 0)))], s, False) for q in ("sit", "stand", "walk") for m in ("off", "dbs") for s in range(5)], [f"{m}_{q}" for q in ("sit", "stand", "walk") for m in ("off", "dbs") for s in range(5)]
def tests1(d, te):
    J, K = [], []
    for m in te:
        mode = m.replace("rest2", "rest") if m != "on_move" else {"on_rest": 1, "off_move": 1}
        if any(k not in d["modes"] for k in ([mode] if isinstance(mode, str) else mode)): continue
        J += [(d, [(40, mode)], s, True) for s in range(4)]; K += [m] * 4
    return J, K
def gather(pool, J, K):
    out = {}; [out.setdefault(k, []).append(r) for k, r in zip(K, pool.map(play, J, chunksize=1))]; return out
def emulator():
    from pdtwin import emulator as E
    U, Y = E.pack_bank(sorted(glob.glob(str(ROOT / "results/bank_*.npz"))), S0); ok = np.isfinite(Y).all(1); U, Y = U[ok], Y[ok]; te = np.random.default_rng(0).permutation(len(U))[:900]; tr = np.setdiff1d(np.arange(len(U)), te)
    em = E.train(U[tr], Y[tr]); P = np.array(E.predict(em, E.jnp.array(U[te], E.jnp.float32)).mean(0)); lb = lambda y: np.log(np.exp(y[:, :E.NB]).mean(1)); print(f"{len(tr)} simulations; log p_beta on 900 unseen: r {np.corrcoef(lb(P), lb(Y[te]))[0,1]:.3f}, median error {np.median(np.abs(lb(P)-lb(Y[te]))):.3f}")
    pickle.dump(E.jax.tree.map(np.array, em), open(ROOT / "results/emulator_stn.pkl", "wb"))
def fit(cohorts, limit=999):
    OUT.mkdir(exist_ok=True); q = K_SITE[S0] / K_HEALTHY
    with get_context("spawn").Pool(4) as pool:
        em = load_emulator(S0); pm = lambda f, J: pool.map(f, J, chunksize=3)
        for f in sorted(glob.glob(str(ROOT / "results/brains/*.pkl"))):
            g = OUT / Path(f).name
            if g.exists() or g.name[:2] not in cohorts or limit < 1: continue
            limit -= 1; t0 = time.time(); z = pickle.load(open(f, "rb")); sc = lambda T: {k: {**t, "S": t["S"] * q, "pb": t["pb"] * q, **({"pbw": t["pbw"] * q} if "pbw" in t else {})} for k, t in T.items()}; T, te = sc(z["train"]), sc(z["test"])      # the very targets of 22, in STN units
            if z["cohort"] == 2:
                ratio = te["dbs_sit"]["pb"] / T["off_sit"]["pb"]; d = fit_brain(T, em, pm, dbs=[dict(mode="off_sit", ratio=ratio)], site=S0); d = fit_electrode(d, [dict(mode="off_sit", ratio=ratio, S=te["dbs_sit"]["S"], S0=T["off_sit"]["S"])], pm); J = tests2(d)
            else: d = fit_brain(T, em, pm, site=S0); J = tests1(d, te)
            d["id"] = z["id"]; pickle.dump(dict(id=z["id"], cohort=z["cohort"], twin=d, train=T, test=te, sim=gather(pool, *J)), open(g, "wb")); print(g.stem, f"loss {d['loss_per_mode']:.1f} (GPi twin {z['twin']['loss_per_mode']:.1f}) coverage {d['electrode']['coverage']:.2f} {time.time()-t0:.0f}s", flush=True)
    print("DONE")
def reread():
    """The released GPi twins, same seeds, both signals."""
    OUTG.mkdir(exist_ok=True)
    with get_context("spawn").Pool(4) as pool:
        for f in sorted(glob.glob(str(ROOT / "results/brains_refined/c2_*.pkl"))) + sorted(glob.glob(str(ROOT / "results/brains/c1_*.pkl"))):
            g = OUTG / Path(f).name
            if g.exists(): continue
            z = pickle.load(open(f, "rb")); J = tests2(z["twin"]) if z["cohort"] == 2 else tests1(z["twin"], z["test"]); pickle.dump(dict(id=z["id"], cohort=z["cohort"], twin=z["twin"], train=z["train"], test=z["test"], sim=gather(pool, *J)), open(g, "wb"))
    print("DONE")
def report():
    A = {k: {Path(f).stem: pickle.load(open(f, "rb")) for f in sorted(glob.glob(str(o / "*.pkl")))} for k, o in (("STN twin", OUT), ("GPi twin", OUTG))}; rng = np.random.default_rng(0); sh = lambda S: np.log(smooth(S[:70]) / smooth(S[:70]).mean()); KS = K_SITE
    pb = lambda z, k, s: np.mean([r[s][0].mean() for r in z["sim"][k]]); sp = lambda z, k, s: np.mean([r[s][1] for r in z["sim"][k]], 0); ch = lambda a, b: np.log(smooth(a[:70]) / smooth(b[:70]))
    def boot(d, ids): U = sorted(set(ids)); ix = {u: np.flatnonzero(ids == u) for u in U}; x = [np.nanmean(d[np.concatenate([ix[u] for u in rng.choice(U, len(U))])]) for _ in range(5000)]; return f"{np.nanmean(d):+.3f} [{np.percentile(x,2.5):+.3f} {np.percentile(x,97.5):+.3f}]"
    WHO = (("STN twin, STN", "STN twin", "vsn"), ("GPi twin, GPi", "GPi twin", "vgi"), ("GPi twin, STN", "GPi twin", "vsn"), ("STN twin, GPi", "STN twin", "vgi"))
    N = [n for n in A["STN twin"] if n[:2] == "c2" and n in A["GPi twin"]]
    if N:
        Z = {k: [A[k][n] for n in N] for k in A}; ids = np.array([z["id"].split("-")[0] for z in Z["STN twin"]]); R = {s: np.array([np.log(z["test"]["dbs_" + s]["pb"] / z["test"]["off_" + s]["pb"]) for z in Z["GPi twin"]]) for s in ("sit", "stand", "walk")}
        for s in R: R[s][R[s] == 0] = np.nan  # identical DBS and OFF recordings in the published data (PD30, standing)
        E = {}; print(f"COHORT 2, {len(N)} hemispheres of {len(set(ids))} patients (twin, signal compared with the patient).  Error of log p_beta(DBS)/p_beta(off); r")
        for w, k, s in WHO:
            e = {q: np.array([np.log(pb(z, "dbs_" + q, s) / pb(z, "off_" + q, s)) for z in Z[k]]) for q in R}; E[w] = np.nanmean([np.abs(e[q] - R[q]) for q in ("stand", "walk")], 0); C = [np.nanmedian([np.corrcoef(sh(sp(z, a + q, s)), sh(z["test"][a + q]["S"]))[0, 1] for z in Z[k]]) for a in ("off_", "dbs_") for q in ("stand", "walk")]; D = [np.nanmedian([np.corrcoef(ch(sp(z, "dbs_" + q, s), sp(z, "off_" + q, s)), ch(z["test"]["dbs_" + q]["S"], z["test"]["off_" + q]["S"]))[0, 1] for z in Z[k]]) for q in ("stand", "walk")]
            off = np.median([abs(np.log(pb(z, "off_" + q, s) / KS[s] / (z["test"]["off_" + q]["pb"] / KS["vsn" if k[0] == "S" else "vgi"]))) for z in Z[k] for q in R]); print(f" {w:14s}" + " | ".join(f"{q} median {np.nanmedian(np.abs(e[q]-R[q])):.3f} r {np.corrcoef(e[q][R[q]==R[q]],R[q][R[q]==R[q]])[0,1]:.2f}" for q in R) + f" | unseen mean {E[w].mean():.3f} | spectrum r off {C[0]:.2f}/{C[1]:.2f} DBS {C[2]:.2f}/{C[3]:.2f}, of the change {D[0]:.2f}/{D[1]:.2f} | p_beta without DBS {off:.3f}")
        E["copy seated"] = np.nanmean([np.abs(R["sit"] - R[q]) for q in ("stand", "walk")], 0); print(f" copy seated    unseen mean {E['copy seated'].mean():.3f}"); [print(f" STN twin - {b:14s}{boot(E['STN twin, STN'] - E[b], ids)}") for b in E if b != "STN twin, STN"]
    N = [n for n in A["STN twin"] if n[:2] == "c1" and n in A["GPi twin"]]
    if N:
        print(f"COHORT 1, {len(N)} patients: median error of p_beta on unseen recordings, spectrum r"); G = {}
        for w, k, s in WHO[:2]:
            for m in ("off_rest", "off_hold", "off_move", "on_rest", "on_hold", "off_rest2", "on_rest2", "on_move"): G[w, m] = np.array([[abs(np.log(pb(A[k][n], m, s) / A[k][n]["test"][m]["pb"])), np.corrcoef(sh(sp(A[k][n], m, s)), sh(A[k][n]["test"][m]["S"]))[0, 1]] if m in A[k][n]["sim"] else [np.nan] * 2 for n in N])
            print(f" {w:14s}" + " | ".join(f"{m} {np.nanmedian(G[w,m][:,0]):.3f} {np.nanmedian(G[w,m][:,1]):.2f}" for (v, m) in G if v == w))
        d = [np.nanmean([G["STN twin, STN", m][:, j] - G["GPi twin, GPi", m][:, j] for (v, m) in G if v[0] == "S"], 0) for j in (0, 1)]; i = np.array(N); print(" STN - GPi: error", boot(d[0], i), " spectrum r", boot(d[1], i))
if __name__ == "__main__": dict(emulator=emulator, fit=lambda: fit(sys.argv[2:3] or ["c2", "c1"], *map(int, sys.argv[3:4])), reread=reread, report=report)[sys.argv[1]]()
