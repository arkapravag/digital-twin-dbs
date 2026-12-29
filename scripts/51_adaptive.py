"""Adaptive DBS on the twins: 130 Hz whose amplitude follows the beta of the last 0.5 s (GPi, read every 0.1 s), against constant DBS.  Seated, bursts and
fluctuations on, 120 s x 2 seeds, 4 twins of each of 10 patients.  Thresholds are percentiles of the twin's own beta without DBS (another run).
  on q A   A uA/cm2 while beta is above percentile q, else 0
  slow     the same, but decided only every 5 s, from the mean beta of the last 5 s
  prop     0 to 1000 uA/cm2, rising linearly between the 20th and 80th percentile
  sham     the amplitudes of the same policy on the same twin's OTHER seed, replayed: same current, but unrelated to the present beta.  Policy minus sham = what timing adds.
Not modelled: stimulation artefacts in the sensed signal, amplitude ramps, side effects, symptoms, after-effects of DBS.
usage: 51_adaptive.py run | report"""
import sys, pickle, time, importlib; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]; from multiprocessing import get_context
import numpy as np
from pdtwin.brain import *
from pdtwin import bursts as BU
IN, OUT = ROOT / "results/mab_response/twins", ROOT / "results/adaptive"; STEP, SENSE, T, F = 100, 500, 120, 130.; NT = 4; CONST = (0, 250, 500, 750, 1000, 1500); AD = {"on 30 1000": (30, 1000), "on 50 1000": (50, 1000), "on 70 1000": (70, 1000), "on 50 1500": (50, 1500), "slow 50 1000": (50, 1000), "prop": None}
fq = np.fft.rfftfreq(SENSE, 1e-3); BB = (fq >= 13) & (fq <= 35); HW = np.hanning(SENSE)
def sense(v): v = v[-SENSE:].astype(float); return np.abs(np.fft.rfft((v - v.mean()) * HW))[BB].sum()
def play(a):
    """pol: number (constant), array (amplitude at every step) or (name, percentiles 0..100 of sensed beta without DBS)."""
    d, pol, seed, sec = a; m = d["reference"]; s = Brain(d).session(seed); v = s.step(2000, m)["vgi"]; V, A, S = [], [], []; buf = v[-SENSE:]; n = sec * 1000 // STEP
    for j in range(n):
        b = sense(buf); S.append(b)
        if isinstance(pol, tuple) and pol[0].startswith("slow"): x = A[-1] if j % 50 else (AD[pol[0]][1] if np.mean(S[-50:]) > pol[1][AD[pol[0]][0]] else 0.)
        elif isinstance(pol, tuple): nm, Q = pol; x = (AD[nm][1] if b > Q[AD[nm][0]] else 0.) if AD[nm] else 1000 * float(np.clip((b - Q[20]) / (Q[80] - Q[20]), 0, 1))
        else: x = float(pol[j]) if isinstance(pol, np.ndarray) else float(pol)
        v = s.step(STEP, m, F, x)["vgi"]; V.append(v); A.append(x); buf = np.concatenate([buf, v])[-SENSE:]
    v = np.concatenate(V).astype(float); w = v.reshape(-1, 1000)[:, -950:]; pb = np.abs(np.fft.rfft(w - w.mean(1, keepdims=True), axis=1))[:, BETA].sum(1) * 100
    return pb.astype(np.float32), np.array(A, np.float32), np.array(S), v.astype(np.float32)
def run():
    OUT.mkdir(exist_ok=True)
    with get_context("spawn").Pool(4) as pool:
        pm = lambda J: pool.map(play, J, chunksize=1)
        for f in sorted(IN.glob("*.pkl")):
            g = OUT / f.name
            if g.exists(): continue
            t0 = time.time(); D = pickle.load(open(f, "rb"))["twins"][:NT]; Q = [np.percentile(r[2], np.arange(101)) for r in pm([(d, 0., 700, 60) for d in D])]
            K = [(i, p, s) for i in range(NT) for p in (*CONST, *AD) for s in (0, 1)]; R = dict(zip(K, pm([(D[i], (p, Q[i]) if isinstance(p, str) else float(p), 800 + s, T) for i, p, s in K])))
            Z = [(i, p, s) for i in range(NT) for p in AD for s in (0, 1)]; R.update(zip([(i, "sham " + p, s) for i, p, s in Z], pm([(D[i], R[i, p, 1 - s][1], 800 + s, T) for i, p, s in Z]))); out = {}
            for i, d in enumerate(D):
                off = np.concatenate([R[i, 0, s][3] for s in (0, 1)]); X = np.abs(np.fft.rfft(off.reshape(-1, 1000)[:, -950:] - off.reshape(-1, 1000)[:, -950:].mean(1, keepdims=True), axis=1)).mean(0); hz = BU.peak(X, FREQ); E = {k: BU.envelope(r[3], hz)[300:-300] for k, r in R.items() if k[0] == i}; th = np.percentile(np.concatenate([E[i, 0, s] for s in (0, 1)]), 75)
                for k, e in E.items():
                    a = e > th; c = np.diff(np.r_[0, a.astype(int), 0]); L = np.flatnonzero(c == -1) - np.flatnonzero(c == 1); r = R[k]; out[k] = dict(logpb=float(np.log(r[0]).mean()), pb=float(r[0].mean()), above=float(a.mean()), long=float((L >= 500).sum() / (len(e) / 60000)), amp=float(r[1].mean()), amp2=float((r[1]**2).mean()), on=float((r[1] > 0).mean()), switches=float((np.diff((r[1] > 0).astype(int)) == 1).sum() / T * 60))
            pickle.dump(out, open(g, "wb")); print(f.stem, f"{time.time()-t0:.0f}s", {p: round(float(np.mean([out[i, p, s]["pb"] / out[i, 0, s]["pb"] for i in range(NT) for s in (0, 1)])), 3) for p in (*CONST, *AD, *("sham " + a for a in AD))}, flush=True)
    print("DONE")
def report():
    Z = [pickle.load(open(f, "rb")) for f in sorted(OUT.glob("c2_*.pkl"))]; n = len(Z); P = [*CONST, *AD, *("sham " + a for a in AD)]; b = np.random.default_rng(0).integers(0, n, (5000, n)); ci = lambda x, d=3: f"{x.mean():+.{d}f} [{np.percentile(x[b].mean(1),2.5):+.{d}f} {np.percentile(x[b].mean(1),97.5):+.{d}f}] {np.sum(x<0)}/{n} lower"
    get = lambda p, k: np.array([np.mean([z[i, p, s][k] for i in range(NT) for s in (0, 1)]) for z in Z]); Y = {(p, k): get(p, k) - (get(0, k) if k == "logpb" else 0) for p in P for k in ("logpb", "above", "long", "amp", "amp2", "on", "switches")}; print(n, "patients"); print(f"{'policy':18s} p_beta  time in high beta  long bursts/min  mean amp  rms amp  on  switches/min")
    for p in P: print(f"{str(p):18s} x{np.exp(Y[p,'logpb'].mean()):.3f}  {Y[p,'above'].mean():.3f}  {Y[p,'long'].mean():.2f}  {Y[p,'amp'].mean():5.0f} {np.sqrt(Y[p,'amp2'].mean()):5.0f}  {Y[p,'on'].mean():.0%}  {Y[p,'switches'].mean():.0f}")
    def same(p, k, by): return np.array([np.interp(Y[p, by][i]**(.5 if by == "amp2" else 1), CONST, [Y[c, k][i] for c in CONST]) for i in range(n)])
    for p in AD:
        print("\n" + p)
        for k in ("logpb", "above", "long"): print(f"  {k:6s} minus sham {ci(Y[p,k]-Y['sham '+p,k])} | minus constant with the same mean current {ci(Y[p,k]-same(p,k,'amp'))} | same energy (rms) {ci(Y[p,k]-same(p,k,'amp2'))} | minus constant 1000 {ci(Y[p,k]-Y[1000,k])}")
if __name__ == "__main__": run() if sys.argv[1] == "run" else report()
