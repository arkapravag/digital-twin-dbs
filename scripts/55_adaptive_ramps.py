"""51 again with amplitude RAMPS (0 to 1000 uA/cm2 takes 0.3 s), because abrupt switching makes beta rebound in the twins (54).  Same twins, seeds, sensing, thresholds
and sham.  p_beta as usual and with a Hann window (a step in the GPi mean leaks into 13-35 Hz otherwise).   usage: 55_adaptive_ramps.py run | report
TWINS=swings in the environment: the twins of 62 (slow swings as in patients), plus "slow 50": decided every 5 s from the mean beta of the last 5 s.
AFTER=5 (with TWINS=swings): DBS effect that fades with this time constant (s); constant DBS is not affected by it and is taken from the run without."""
import sys, os, pickle, time, importlib; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]; from multiprocessing import get_context
import numpy as np
from pdtwin.brain import Brain, BETA, FREQ
from pdtwin import bursts as BU
A = importlib.import_module("51_adaptive"); C = importlib.import_module("63_switch_course"); OUT = ROOT / "results/adaptive_ramps"; T, NT = A.T, A.NT; CONST = (0, 250, 500, 750, 1000); AD = {"on 30": 30, "on 50": 50, "on 70": 70}; NEW = os.environ.get("TWINS") == "swings"; IN = ROOT / "results/mab_swings/twins" if NEW else A.IN; OUT = ROOT / "results/adaptive_swings" if NEW else OUT; AD = {**AD, "slow 50": 50} if NEW else AD; TAU = os.environ.get("AFTER"); OLD = OUT; OUT = ROOT / f"results/adaptive_after{TAU}" if TAU else OUT; AD = AD if TAU in (None, "5") else {"on 50": 50}; SLEW = 1000 * A.STEP / 300; h = np.hanning(950)
def play(a):
    d, pol, seed, sec = a; m = d["reference"]; s = Brain(d).session(seed); buf = s.step(2000, m)["vgi"][-A.SENSE:]; V, X, S, x = [], [], [], 0.
    for j in range(sec * 1000 // A.STEP):
        b = A.sense(buf); S.append(b)
        if isinstance(pol, tuple):
            if not pol[0].startswith("slow") or j % 50 == 0: want = 1000. if (np.mean(S[-50:]) if pol[0].startswith("slow") else b) > pol[1][AD[pol[0]]] else 0.
            x += float(np.clip(want - x, -SLEW, SLEW)); x = 0. if x < 1 else x
        else: x = float(pol[j]) if isinstance(pol, np.ndarray) else float(pol)
        v = s.step(A.STEP, m, A.F, x)["vgi"]; V.append(v); X.append(x); buf = np.concatenate([buf, v])[-A.SENSE:]
    v = np.concatenate(V).astype(float); w = v.reshape(-1, 1000)[:, -950:]; w = w - w.mean(1, keepdims=True); P = [np.abs(np.fft.rfft(y, axis=1)) for y in (w, w * h)]
    return [p[:, BETA].sum(1) for p in P], np.array(X), np.array(S), v.astype(np.float32), P[0].mean(0)
def run():
    OUT.mkdir(exist_ok=True)
    with get_context("spawn").Pool(4) as pool:
        pm = lambda J: pool.map(play, J, chunksize=1)
        for f in sorted(IN.glob("*.pkl")):
            g = OUT / f.name
            if g.exists(): continue
            t0 = time.time(); D = pickle.load(open(f, "rb"))["twins"][:NT]; D = [C.with_after(d, f.stem, i, float(TAU)) for i, d in enumerate(D)] if TAU else D; old = pickle.load(open(OLD / f.name, "rb")) if TAU else {}; Q = [np.percentile(r[2], np.arange(101)) for r in pm([(d, 0., 700, 60) for d in D])]
            K = [(i, p, s) for i in range(NT) for p in ((0, *AD) if TAU else (*CONST, *AD)) for s in (0, 1)]; R = dict(zip(K, pm([(D[i], (p, Q[i]) if isinstance(p, str) else float(p), 800 + s, T) for i, p, s in K])))
            Z = [(i, p, s) for i in range(NT) for p in AD for s in (0, 1)]; R.update(zip([(i, "sham " + p, s) for i, p, s in Z], pm([(D[i], R[i, p, 1 - s][1], 800 + s, T) for i, p, s in Z]))); out = {}
            for i in range(NT):
                hz = BU.peak(R[i, 0, 0][4] + R[i, 0, 1][4], FREQ); E = {k: BU.envelope(r[3], hz)[300:-300] for k, r in R.items() if k[0] == i}; th = np.percentile(np.concatenate([E[i, 0, s] for s in (0, 1)]), 75)
                for k, e in E.items(): a = e > th; c = np.diff(np.r_[0, a.astype(int), 0]); L = np.flatnonzero(c == -1) - np.flatnonzero(c == 1); r = R[k]; out[k] = dict(logpb=float(np.log(r[0][0]).mean()), loghann=float(np.log(r[0][1]).mean()), above=float(a.mean()), long=float((L >= 500).sum() / (len(e) / 60000)), amp=float(r[1].mean()), amp2=float((r[1]**2).mean()))
            out = {**{k: v for k, v in old.items() if k[1] in CONST}, **out}; pickle.dump(out, open(g, "wb")); print(f.stem, f"{time.time()-t0:.0f}s", flush=True)
    print("DONE")
def report():
    Z = [pickle.load(open(f, "rb")) for f in sorted(OUT.glob("c2_*.pkl"))]; n = len(Z); b = np.random.default_rng(0).integers(0, n, (5000, n)); ci = lambda x: f"{x.mean():+.3f} [{np.percentile(x[b].mean(1),2.5):+.3f} {np.percentile(x[b].mean(1),97.5):+.3f}] {np.sum(x<0)}/{n}"; P = [*CONST, *AD, *("sham " + a for a in AD)]; ks = ("logpb", "loghann", "above", "long", "amp", "amp2")
    Y = {(p, k): np.array([np.mean([z[i, p, s][k] - (z[i, 0, s][k] if k[:3] == "log" else 0) for i in range(NT) for s in (0, 1)]) for z in Z]) for p in P for k in ks}; print(n, "patients | p_beta, windowed p_beta, time in high beta, long bursts/min, mean amp, rms amp")
    for p in P: print(f"{str(p):12s} x{np.exp(Y[p,'logpb'].mean()):.3f} x{np.exp(Y[p,'loghann'].mean()):.3f} {Y[p,'above'].mean():.3f} {Y[p,'long'].mean():.2f} {Y[p,'amp'].mean():5.0f} {np.sqrt(Y[p,'amp2'].mean()):5.0f}")
    for p in AD:
        print(p, "(differences; negative = less beta; patients with less)"); sa = np.sqrt(Y[p, "amp2"])
        for k in ks[:4]: at = lambda x: np.array([np.interp(x[i], CONST, [Y[c, k][i] for c in CONST]) for i in range(n)]); print(f"  {k:8s} minus sham {ci(Y[p,k]-Y['sham '+p,k])} | constant, same mean current {ci(Y[p,k]-at(Y[p,'amp']))} | constant, same energy {ci(Y[p,k]-at(sa))} | constant 1000 {ci(Y[p,k]-Y[1000,k])}")
if __name__ == "__main__": run() if sys.argv[1] == "run" else report()
