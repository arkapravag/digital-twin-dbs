"""Refit how the twins respond to DBS settings other than the clinical one.  Two numbers shared by all patients, plus a new coverage for each:
  scale  the DBS current that acts on a cell / nominal current.  Fitted to the two 130 Hz amplitude series (Berlin, 2 mA = 1000 uA/cm2; London, 3 V = 1000).
  drive  how much DBS near 60 Hz amplifies the input reaching the STN.  Fitted to beta power at 60 Hz (Stanford 2015).
Coverage always restores the patient's OWN measured effect of clinical DBS.  Not used: 185 Hz series, 130 Hz / 1.35 V, STN signal, standing and walking.
usage: 46_dbs_response.py table | drive | twins | report"""
import sys, glob, json, pickle; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); from multiprocessing import get_context
import numpy as np
from pdtwin.brain import *
OUT = ROOT / "results/dbs_settings"; EXP = 1.37; W = np.where(FREQ[:70] > 0, np.maximum(FREQ[:70], 1.)**-EXP, 0) * BETA[:70]; m = "off_sit"
CV = np.array([.05, .12, .25, .45, .7, 1.]); AM = np.array([125, 200, 300, 400, 550, 750, 1000, 1500])
def twins(): return [(z["id"], z["twin"], z["test"] if "test" in z else pickle.load(open(ROOT / f"results/brains_refined/c2_{z['id']}.pkl", "rb"))["test"]) for z in (pickle.load(open(f, "rb")) for f in sorted(glob.glob(str(ROOT / "results/brains_burst/c2_*.pkl"))))]
def put(d, **k): return {**d, "electrode": {**d["electrode"], **k}}
def play(a):
    d, mode, f, amp, s, T = a; v = Brain(d).simulate([(1, mode, f, amp), (T, mode, f, amp)], seed=s, drift=False)["vgi"][1000:].astype(float).reshape(T, -1)[:, -NW:]; F = np.abs(np.fft.rfft(v - v.mean(1, keepdims=True), axis=1))[:, :70]
    return np.log((F[:, BETA[:70]]).sum(1).mean()), np.log((F**2 * W).sum(1).mean())                       # log p_beta, log beta power
def table(pool):
    g = OUT / "response_table.pkl"
    if g.exists(): return
    D = twins(); K = [(0, 0)] + [(c, a) for c in CV for a in AM]; R = pool.map(play, [(put(d, coverage=float(c or .5)), m, 130, a, 6000 + s, 10) for _, d, _ in D for c, a in K for s in range(3)], chunksize=8)
    pickle.dump(dict(E=np.array(R).reshape(len(D), len(K), 3, 2).mean(2)), open(g, "wb"))
def own(D): return np.array([np.log(t["dbs_sit"]["pb"] / t["off_sit"]["pb"]) for *_, t in D])
def curves(scale, D, nominal):
    """Population mean change of log beta power at nominal amplitudes, every twin at the coverage that gives its own patient's effect at 1000."""
    E = pickle.load(open(OUT / "response_table.pkl", "rb"))["E"]; E = (E[:, 1:] - E[:, :1]).reshape(len(D), len(CV), len(AM), 2); la = np.log(AM); fc = np.linspace(0, 1, 41); X = []; C = []; miss = []
    at = lambda e, a: np.array([np.interp(np.log(a), np.r_[np.log(60), la], np.r_[0, y]) if a > 0 else 0. for y in e])                                 # e: coverage x amplitude
    for e, w in zip(E, own(D)):
        f = np.interp(fc, np.r_[0, CV], np.r_[0, at(e[..., 0], 1000 * scale)]); i = int(np.argmin((f - w)**2 + 1e-4 * fc)); C.append(fc[i]); miss.append(f[i] - w); X.append([np.interp(fc[i], np.r_[0, CV], np.r_[0, at(e[..., 1], a * scale)]) for a in nominal])
    return np.array(X), np.array(C), np.array(miss)
def fit_scale(D, show=False):
    P = json.load(open(OUT / "published.json")); b, l = P["berlin2022"], P["london2011"]; bl = [(np.array(b["mA"][1:]) * 500, np.log(np.array(b["beta"][1:]) / b["beta"][0])), (np.array(l["V"]) * 1000 / 3, np.log(np.array(l["peak_pct"]) / 100))]; S = np.arange(.15, 1.21, .05); L = []
    for s in S:
        q = []
        for a, y in bl: x = curves(s, D, a)[0].mean(0); k = (x @ y) / (x @ x); q.append(((y - k * x)**2).sum() / ((y - y.mean())**2).sum())     # shape only: these patients' effect is deeper
        x = curves(s, D, [500, 1000]); L.append((q[0], q[1], x[0].mean(0)[0] / x[0].mean(0)[1], np.abs(x[2]).mean(), x[1].mean()))
    L = np.array(L); s = float(S[L[:, :2].sum(1).argmin()])
    if show: print("scale | unexplained Berlin, London | effect at 500 / at 1000 | misfit of own clinical effect | coverage"); [print(f" {x:.2f}", v.round(3)) for x, v in zip(S, L)]; print("best together", round(s, 2), "Berlin alone", S[L[:, 0].argmin()].round(2), "London alone", S[L[:, 1].argmin()].round(2))
    return s
def drive(pool):
    D = twins(); s = fit_scale(D, True); C = curves(s, D, [1000])[1]; V = (0., .5, 1., 1.5, 2., 3.); K = [(60, 1000, v) for v in V]; J = [(put(d, coverage=float(max(c, .02)), response=dict(scale=s, drive=v, width=.32)), m, f, a, 6100 + q, 10) for (_, d, _), c in zip(D, C) for f, a, v in [(0, 0, 0.)] + K for q in range(3)]
    R = np.array(pool.map(play, J, chunksize=8)).reshape(len(D), -1, 3, 2).mean(2); y = (R[:, 1:, 1] - R[:, :1, 1]).mean(0) / np.log(10); S = json.load(open(OUT / "published.json"))["stanford2015"]; g = np.array(S["freq_hz"]); q = (g >= 13) & (g <= 35); want = np.mean([np.log10(np.mean(np.array(v["d60"])[q]) / np.mean(np.array(v["base"])[q])) for v in S["spectra"].values()])
    print("60 Hz / 1000, log10 beta power by drive", dict(zip(V, y.round(3))), "patients", want.round(3)); v = float(np.interp(want, np.maximum.accumulate(y), V)); print("drive", v); json.dump(dict(scale=round(s, 2), drive=round(v, 2), width=.32), open(OUT / "response.json", "w"))
def refit(d, resp, ratio, pm, start=None):
    """Give a twin the response and find the coverage that restores this effect (p_beta ratio) of clinical DBS."""
    c = start or min(1., d["electrode"]["coverage"] * 1.5); d = put(d, response=resp, coverage=float(np.clip(c, .03, 1)))
    for _ in range(2): d = fit_coverage(d, [dict(mode=d["reference"], ratio=ratio)], pm); d["electrode"].pop("coverage_without_bursts", None)
    return d
def make(pool):
    resp = json.load(open(OUT / "response.json")); pm = lambda f, J: pool.map(f, J, chunksize=1); (ROOT / "results/brains_response").mkdir(exist_ok=True); D = twins(); C = curves(resp["scale"], D, [1000])[1]
    for (i, d, t), c in zip(D, C):
        g = ROOT / f"results/brains_response/c2_{i}.pkl"
        if g.exists(): continue
        n = refit(d, resp, t["dbs_sit"]["pb"] / t["off_sit"]["pb"], pm, start=float(c)); K = [(w, q, x) for w in (d, n) for q in ("sit", "stand", "walk") for x in (0, 1000)]
        R = np.array(pm(play, [(w, "off_" + q, 130, x, 6500 + s, 20) for w, q, x in K for s in range(6)])).reshape(2, 3, 2, 6, 2)[..., 0].mean(-1); pickle.dump(dict(id=i, twin=n, coverage=(d["electrode"]["coverage"], n["electrode"]["coverage"]), effect=R[..., 1] - R[..., 0], patient=np.array([np.log(t["dbs_" + q]["pb"] / t["off_" + q]["pb"]) for q in ("sit", "stand", "walk")])), open(g, "wb")); print(i, d["electrode"]["coverage"], "->", n["electrode"]["coverage"], (R[..., 1] - R[..., 0]).round(2).tolist(), flush=True)
    print("DONE")
def report(pool=None):
    Z = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(str(ROOT / "results/brains_response/c2_*.pkl")))]; ids = np.array([z["id"].split("-")[0] for z in Z]); u = sorted(set(ids)); rng = np.random.default_rng(0); B = [np.concatenate([np.flatnonzero(ids == x) for x in rng.choice(u, len(u))]) for _ in range(5000)]
    P = np.array([z["patient"] for z in Z]); P[P == 0] = np.nan; E = np.array([z["effect"] for z in Z]); e = abs(E - P[:, None]); d = np.nanmean(e[:, 1, 1:], -1) - np.nanmean(e[:, 0, 1:], -1); b = [np.nanmean(d[x]) for x in B]
    print(len(Z), "hemispheres. Error of clinical DBS effect (log p_beta), sitting / standing / walking: before", np.nanmean(e[:, 0], 0).round(3), "after", np.nanmean(e[:, 1], 0).round(3), f"| unseen postures after - before {np.nanmean(d):+.3f} [{np.percentile(b,2.5):+.3f} {np.percentile(b,97.5):+.3f}] | mean effect sitting patient {np.nanmean(P[:,0]):.3f} before {E[:,0,0].mean():.3f} after {E[:,1,0].mean():.3f} | coverage at 1: {np.mean([z['coverage'][1]>.98 for z in Z]):.0%}")
if __name__ == "__main__":
    with get_context("spawn").Pool(4) as pool: dict(table=table, drive=drive, twins=make, report=report)[sys.argv[1]](pool)
