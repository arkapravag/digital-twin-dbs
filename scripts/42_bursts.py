"""Realistic beta bursts: a rhythmic STN input in bursts at the patient's beta peak, fitted per patient (pdtwin/bursts.py, brain.fit_bursts).
c1: 20 patients with recordings over time; fitted on the first half of the rest recordings (OFF and ON), scored on the second half.  hold/move get the bursts of
rest in the same medication state.
usage: 42_bursts.py fit | report      (needs data/patients.pkl and data/raw_lfp)"""
import sys, glob, pickle, time; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); from multiprocessing import get_context
import numpy as np
from pdtwin.brain import *
from pdtwin import bursts as BU, patient as PT
OLD, OUT = ROOT / "results/brains_fluct", ROOT / "results/brains_burst"; NS = 4
def halves(id):
    """{mode: ((signal, valid) first half, second half)}, 1/f background removed, of the contact pair and recordings the twin was fitted on."""
    h = {h["id"]: h for h in pickle.load(open(ROOT / "data/patients.pkl", "rb"))}[id]; o = {}
    for st in ("OFF", "ON"):
        r = h["rec"].get(("fit", st))
        for p in glob.glob(str(ROOT / f"data/raw_lfp/{h['sub']}_*Med{st.capitalize()}*.npz")) if r else ():
            if "_Move" in p: continue
            L = PT.load(p)
            if h["pair"] in L and abs(L[h["pair"]][1].mean() - r["valid"]) < 1e-9: x, ok = L[h["pair"]]; x = BU.whiten(x, h["rec"]["fit", "OFF"]["ap_exp"]); n = len(x) // 2; o[f"{st.lower()}_rest"] = ((x[:n], ok[:n]), (x[n:], ok[n:]))
    return o
def play(a):
    d, m, s, hz = a; o = Brain(d).simulate([(40, m)], seed=s); v = o["vgi"].astype(float); return o["p_beta"], np.mean([np.abs(np.fft.rfft(w - w.mean()))[:70] * 100 for w in v.reshape(40, -1)[:, -NW:]], 0)
def long(a): d, m, s, hz = a; return BU.stats(Brain(d).simulate([(150, m)], seed=s)["vgi"], hz)
def fit():
    OUT.mkdir(exist_ok=True)
    with get_context("spawn").Pool(4) as pool:
        pm = lambda f, J: pool.map(f, J, chunksize=1)
        for f in sorted(OLD.glob("c1_*.pkl")):
            g = OUT / f.name
            if g.exists(): continue
            t0 = time.time(); old = pickle.load(open(f, "rb"))["twin"]; z = pickle.load(open(ROOT / "results/brains" / f.name, "rb")); H = {m: x for m, x in halves(z["id"]).items() if m in old["modes"]}; T, U = {}, {}
            for m, (a, b) in H.items(): hz = BU.peak(z["train"][m]["S"], FREQ); T[m] = dict(BU.stats(a[0], hz, a[1]), hz=hz); U[m] = dict(BU.stats(b[0], hz, b[1]), hz=hz)
            d = fit_bursts(old, T, pm); d = copy_bursts(d, {m: m[:-4] + "rest" for m in d["modes"] if m not in T and m[:-4] + "rest" in T}, pm); d = fit_fluctuations(d, z["train"], pm)
            K = [(m, s) for m in d["modes"] for s in range(NS)]; sim = {}
            for k, r in zip(K, pm(play, [(d, *k, None) for k in K])): sim.setdefault((k[0], "free"), []).append(r)
            J = [(w, m, s) for w in ("old", "new") for m in T for s in (31, 32, 33)]; B = dict(zip(J, pm(long, [(old if w == "old" else d, m, s, T[m]["hz"]) for w, m, s in J])))
            pickle.dump(dict(id=z["id"], twin=d, sim=sim, train=T, test=U, burst=B), open(g, "wb")); print(z["id"], {m: tuple(round(v["burst"][k], 2) for k in ("hz", "amp", "dur", "gap", "x0", "misfit")) if "burst" in v else None for m, v in d["modes"].items() if m in T}, f"{time.time()-t0:.0f}s", flush=True)
    print("DONE")
def report():
    Z = [pickle.load(open(f, "rb")) for f in sorted(OUT.glob("c1_*.pkl"))]; E = [(z, m) for z in Z for m in z["train"]]; ids = np.array([z["id"] for z, _ in E]); u = sorted(set(ids)); bs = np.random.default_rng(0).integers(0, len(u), (5000, len(u)))
    av = lambda z, w, m: {k: np.mean([z["burst"][w, m, s][k] for s in (31, 32, 33)], 0) for k in ("long", "rate", "dur", "cv", "ac")}; ci = lambda x: (lambda v: f"{v.mean():+.3f} [{np.percentile(v[bs].mean(1),2.5):+.3f} {np.percentile(v[bs].mean(1),97.5):+.3f}]")(np.array([x[ids == p].mean() for p in u]))
    for st in ("off_rest", "on_rest"):
        q = [(z, m) for z, m in E if m == st]; print(f"{st}, {len(q)} patients, against the UNSEEN half")
        S = {"patient, unseen half": [z["test"][m] for z, m in q], "patient, fitted half": [z["train"][m] for z, m in q], "twin before": [av(z, "old", m) for z, m in q], "twin with bursts": [av(z, "new", m) for z, m in q]}; ref = S["patient, unseen half"]
        for n, s in S.items():
            g = lambda k: np.array([x[k] for x in s]); e = lambda k: f"{np.mean(g(k)):.2f} (r {np.corrcoef(g(k), [x[k] for x in ref])[0,1]:+.2f})"; print(f" {n:21s} long/min {e('long')} | mean duration ms {e('dur')} | bursts/min {np.mean(g('rate')):.0f} | envelope cv {e('cv')} | autocorr 150/300/500 ms", g("ac").mean(0).round(2))
    er = lambda w: {k: np.array([abs(f(av(z, w, m)) - f(z["test"][m])) for z, m in E]) for k, f in dict(long=lambda s: s["long"], dur=lambda s: np.log(s["dur"]), cv=lambda s: np.log(s["cv"])).items()}; a, b = er("new"), er("old"); print("error with bursts - before, 95% CI over patients:", {k: ci(a[k] - b[k]) for k in a})
    sh = lambda S: np.log(smooth(S) / smooth(S).mean()); sm = lambda x: np.convolve(np.log(x), np.ones(5) / 5, "valid").std(); A = []
    for z in Z:
        q, o = pickle.load(open(ROOT / f"results/brains/c1_{z['id']}.pkl", "rb")), pickle.load(open(OLD / f"c1_{z['id']}.pkl", "rb"))
        for m in z["twin"]["modes"]:
            te = q["test"].get(m)
            if te is None or len(te["pbw"][::2]) < 40: continue
            pc = [te["pbw"][::2][i:i + 40] for i in range(0, len(te["pbw"][::2]) - 39, 40)]; ref = (autocov(pc)[0]**.5, np.mean([sm(x) for x in pc])); row = []
            for w in (o, z): P, S = zip(*w["sim"][m, "free"]); row.append([np.log(np.mean(P) / te["pb"]), np.log(autocov(P)[0]**.5 / ref[0]), np.log(np.mean([sm(x) for x in P]) / ref[1]), np.corrcoef(sh(np.mean(S, 0)), sh(te["S"][:70]))[0, 1]])
            A.append((z["id"], row))
    ids = np.array([a[0] for a in A]); A = np.array([a[1] for a in A]); print(len(A), "patient-modes, unseen half:")
    for i, n in enumerate(("before", "with bursts")): print(f" {n:12s} p_beta error median {np.median(abs(A[:,i,0])):.3f} mean {abs(A[:,i,0]).mean():.3f} bias {A[:,i,0].mean():+.3f} | 1-s SD ratio {np.exp(np.median(A[:,i,1])):.2f} | 5-s SD ratio {np.exp(np.median(A[:,i,2])):.2f} | spectrum r {np.median(A[:,i,3]):.2f}")
    print(" with bursts - before: p_beta error", ci(abs(A[:, 1, 0]) - abs(A[:, 0, 0])), "| 1-s SD error", ci(abs(A[:, 1, 1]) - abs(A[:, 0, 1])), "| 5-s SD error", ci(abs(A[:, 1, 2]) - abs(A[:, 0, 2])), "| spectrum r", ci(A[:, 1, 3] - A[:, 0, 3]))
if __name__ == "__main__": dict(fit=fit, report=report)[sys.argv[1]]()
