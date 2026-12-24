#!/usr/bin/env python3
"""Build a BGT digital twin from ONE patient's STN-LFP.

  python3 fit_patient.py --off off.csv --fs 1000 [--on on.csv] [--dbs-ratio 0.8] --out twin.json

--dbs-ratio: measured p_beta during clinical DBS / p_beta without; sets how many STN cells DBS reaches.
Without it the population value is used.

Input: one bipolar STN-LFP channel, any amplitude unit (same contact pair and same unit for OFF and ON),
as .csv/.txt (one column) or .npy; >= 60 s of rest, fs >= 200 Hz.  Output JSON holds the parameters, the
medication effect and achieved vs target p_beta.  Use pdtwin.closedloop.TwinPatient to stimulate it.
"""
import argparse, json, pickle, sys, warnings; warnings.filterwarnings("ignore")
from pathlib import Path
from multiprocessing import get_context
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
import numpy as np
from pdtwin.twin import *
from pdtwin.patient import features, FS
from scipy.signal import resample_poly, butter, sosfiltfilt
from fractions import Fraction

def read(p, fs):
    x = np.load(p) if str(p).endswith(".npy") else np.loadtxt(p, delimiter=",", ndmin=1)
    x = np.asarray(x, float).squeeze()
    if x.ndim != 1: sys.exit(f"{p}: expected one channel, got shape {x.shape}")
    if len(x) < 55 * fs: sys.exit(f"{p}: need at least 55 s, got {len(x)/fs:.0f} s")
    if not np.isfinite(x).all(): sys.exit(f"{p}: contains NaN/inf")
    r = Fraction(FS / fs).limit_denominator(1000); x = resample_poly(x - x.mean(), r.numerator, r.denominator)
    x = sosfiltfilt(butter(4, 1, "high", fs=FS, output="sos"), x); s = 1.4826 * np.median(np.abs(x - np.median(x)))
    ok = np.ones(len(x), bool); ok[:500] = ok[-500:] = False
    for k in np.flatnonzero(np.abs(x) > 8 * s): ok[max(0, k - 200):k + 200] = False
    if ok.mean() < .3: sys.exit(f"{p}: more than 70 % of the signal rejected as artifact")
    return x, ok

def sim(a):
    p, med_effect, med, seed, T = a; o = run(apply_med(p, med_effect, med), tmax=T, seed=seed)
    return (summarize(o), o["rate"]) if o["ok"] else None

def score(pool, C, tg, n, T, seed0):
    J = [(c["p"], c["m"], md, seed0 + s, T) for c in C for md, st in ((0, "OFF"), (1, "ON")) if st in tg for s in range(n)]
    R = iter(pool.map(sim, J)); 
    for c in C:
        c["L"] = .15 * sum((v / .5)**2 for v in c["m"].values()); c["res"] = {}
        for st in ("OFF", "ON"):
            if st not in tg: continue
            r = [next(R) for _ in range(n)]
            if any(q is None for q in r): c["L"] = 1e9; continue
            z = dict(S=np.mean([q[0]["S"] for q in r], 0), pb=float(np.mean([q[0]["pb"] for q in r])), cv=float(np.mean([q[0]["cv"] for q in r])))
            rt = np.mean([q[1] for q in r], 0); c["L"] += float(loss_terms(z, rt, tg[st]).sum()); c["res"][st] = dict(z, rate=rt)
    return sorted(C, key=lambda c: c["L"])

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--off", required=True); ap.add_argument("--on"); ap.add_argument("--fs", type=float, required=True)
    ap.add_argument("--dbs-ratio", type=float); ap.add_argument("--out", default="twin.json"); ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    if a.dbs_ratio is not None and not .2 <= a.dbs_ratio <= 1.2: sys.exit("--dbs-ratio must be between 0.2 and 1.2")
    if a.fs < 200: sys.exit("sampling rate must be >= 200 Hz")
    import pdtwin.emulator as E
    F = {"OFF": features(*read(a.off, a.fs))}
    if a.on: F["ON"] = features(*read(a.on, a.fs))
    tg = {k: target(v, F["OFF"]) for k, v in F.items()}; vec = lambda t: np.concatenate([np.log(smooth(t["S"])), [t["cv"]]])
    em = pickle.load(open(ROOT / "results/emulator.pkl", "rb")); em = E.jax.tree.map(E.jnp.array, em)
    rng = np.random.default_rng(0); pool = get_context("spawn").Pool(a.workers); C = []
    for rd in range(3):
        st = rng.uniform(.05, .95, (40, E.D))
        if C: st[:12] = np.clip(np.array([c["u"] for c in C[:4] for _ in range(3)]) + rng.normal(0, .05, (12, E.D)), .01, .99)
        u, m, _ = E.propose_j(em, vec(tg["OFF"]), vec(tg["ON"]) if a.on else None, st, seed=rd); new = []
        for k in range(40):
            if len(new) < 8 and all(np.abs(np.array(u[k]) - n["u"]).max() > .06 for n in new):
                uu = np.array(u[k], float); new.append(dict(u=uu, p=to_params(uu), m=dict(zip(MNAMES, (MLO + np.array(m[k], float) * (MHI - MLO)).tolist()))))
        C = sorted(C + score(pool, new, tg, 2, 5500., 100 * rd), key=lambda c: c["L"]); print(f"round {rd}: best loss {C[0]['L']:.2f}", flush=True)
    b = score(pool, C[:5], tg, 4, 8500., 9000)[0]; b = score(pool, [b], tg, 6, 10500., 9900)[0]      # choose, then report on fresh seeds
    out = dict(params={k: float(v) for k, v in b["p"].items()}, med_effect=b["m"] if a.on else None, k_healthy=K_HEALTHY,
        aperiodic_off=dict(offset=F["OFF"]["ap_off"], exponent=F["OFF"]["ap_exp"]),
        fit={s: dict(p_beta_target=float(tg[s]["pb"]), p_beta_twin=b["res"][s]["pb"], error_pct=float(100 * (b["res"][s]["pb"] / tg[s]["pb"] - 1)),
             rates_hz=dict(zip(("TH", "STN", "GPe", "GPi"), b["res"][s]["rate"].astype(float).round(1).tolist()))) for s in tg}, loss=b["L"])
    if a.dbs_ratio is not None:
        from pdtwin.closedloop import calibrate_coverage
        out["dbs_coverage"], got, out["dbs_curve"] = calibrate_coverage(b["p"], a.dbs_ratio, map=pool.map); print(f"DBS: target ratio {a.dbs_ratio:.2f}, twin {got:.2f} at coverage {out['dbs_coverage']}")
        if abs(np.log(got / a.dbs_ratio)) > .1: print("WARNING: this DBS response could not be matched")
    json.dump(out, open(a.out, "w"), indent=1); print(json.dumps(out["fit"], indent=1)); pool.close()
    if any(abs(v["error_pct"]) > 15 for v in out["fit"].values()): print("WARNING: p_beta error above 15 % - treat this twin with caution")
if __name__ == "__main__": main()
