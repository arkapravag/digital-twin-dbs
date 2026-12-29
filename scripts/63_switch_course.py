"""How fast does beta fall when DBS starts, and return when it stops?  Twins against published recordings.
Patients (Wiest et al. 2020, doi:10.1016/j.nbd.2020.105019, 13 STN, 130 Hz, 0.2 s ramp): first significant fall within 0.5 s; back at baseline 8.9 +- 2.7 s after the end.
Percept recordings (doi:10.1038/s41531-022-00301-2, 10 STN): back at baseline after 13 s in 60 % of patients.
Twins: (20 s off, 20 s on) x 2 + 20 s off, 3 twins per patient, 130 Hz, 1000 uA/cm2, against the same seeds without DBS.  Beta = 13-35 Hz amplitude of the GPi voltage.
usage: 63_switch_course.py run | report   (AFTER=seconds in the environment: time constant of the after-effect; 0 = without)"""
import sys, os, pickle, time; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT)]; from multiprocessing import get_context
import numpy as np
from pdtwin.brain import *
IN = ROOT / "results/mab_swings/twins"; TAU = os.environ.get("AFTER"); OUT = ROOT / "results" / f"switch_course{'' if TAU is None else '_' + TAU}.pkl"; ON = 20; CYC = 2; SEC = 2 * ON * CYC + ON; BIN = 250
def amp(j): t = j % (20 * ON) - 10 * ON; return 0. if t < 0 else min(1., (t + 1) / 2) * 1000.                    # 0.1 s steps, 0.2 s ramp
def envelope(v):
    from scipy.signal import butter, sosfiltfilt, hilbert
    v = np.asarray(v, float); e = np.abs(hilbert(sosfiltfilt(butter(3, (13, 35), "bandpass", fs=1000, output="sos"), v - v.mean()))); return e.reshape(-1, BIN).mean(1).astype(np.float32)
def play(a):
    d, on, seed = a; m = d["reference"]; s = Brain(d).session(seed, drift=False); s.step(2000, m); return envelope(np.concatenate([s.step(100, m, 130. * on, amp(j) * on)["vgi"] for j in range(SEC * 10)]))
def with_after(d, name, i, tau):
    """Twin i of a patient with the after-effect; its strength is the twin's own effect at 130 Hz / 1000, already measured for scripts/50."""
    q = np.log(pickle.load(open(ROOT / "results/prior_search" / f"{name}.pkl", "rb"))[:, i]).mean(-1); return {**d, "electrode": {**d["electrode"], "after": {**AFTER, "tau": tau, "effect": float(q[15] - q[0])}}}      # 15, 0: 130 Hz / 1000 and off in the grid of 50
def run():
    t0 = time.time(); W = [(f.stem, i, d) for f in sorted(IN.glob("*.pkl")) for i, d in enumerate(pickle.load(open(f, "rb"))["twins"][:3])]
    if TAU is not None: W = [(p, i, with_after(d, p, i, float(TAU))) for p, i, d in W]
    with get_context("spawn").Pool(4) as pool: R = pool.map(play, [(d, on, 1300 + 10 * n + s) for n, (_, _, d) in enumerate(W) for s in range(2) for on in ((0, 1) if TAU is None else (1,))], chunksize=2)
    if TAU is not None: R = np.stack([pickle.load(open(ROOT / "results/switch_course.pkl", "rb"))["env"][:, :, 0], np.array(R).reshape(len(W), 2, -1)], 2)      # without DBS nothing changes
    pickle.dump(dict(id=[p for p, *_ in W], env=np.array(R).reshape(len(W), 2, 2, -1)), open(OUT, "wb")); print("DONE", f"{time.time()-t0:.0f}s")
def report():
    z = pickle.load(open(OUT, "rb")); ids = np.array(z["id"]); L = np.log(z["env"]); n = 1000 // BIN; D = (L[:, :, 1] - L[:, :, 0]).mean(1); C = D[:, :2 * ON * CYC * n].reshape(len(D), CYC, -1); C = np.stack([D[:, (2 * c * ON + ON - 5) * n:(2 * c * ON + 3 * ON) * n] for c in range(CYC)]).mean(0)   # from 5 s before the start to 20 s after the end
    P = np.stack([C[ids == p].mean(0) for p in np.unique(ids)]); t = (np.arange(P.shape[1]) + .5) / n - 5; ste = P[:, (t > 5) & (t < ON)].mean(1); b = np.random.default_rng(0).integers(0, len(P), (4000, len(P)))
    print(f"{len(P)} patients, {len(D)} twins. Beta amplitude, log ratio to the same twin without DBS. Steady DBS effect {ste.mean():+.3f}")
    for nm, o, W in (("after the start", 0, ((-1, 0), (0, .25), (.25, .5), (.5, 1), (1, 2), (2, 5), (5, 20))), ("after the end", ON, ((0, .25), (.25, .5), (.5, 1), (1, 2), (2, 4), (4, 6), (6, 9), (9, 13), (13, 20)))):
        for a, c in W: x = P[:, (t >= o + a) & (t < o + c)].mean(1); q = x[b].mean(1); print(f"  {a:5.2f} to {c:5.2f} s {nm:15s} {x.mean():+.3f} [{np.percentile(q,2.5):+.3f} {np.percentile(q,97.5):+.3f}]  {x.mean()/ste.mean():5.0%} of the steady effect")
if __name__ == "__main__": run() if sys.argv[1] == "run" else report()
