#!/usr/bin/env python3
"""Build a digital twin from one patient's STN-LFP recordings.

  python3 make_twin.py --id P01 --fs 1000 --rec off_rest=off.csv --rec on_rest=on.csv --rec off_walk=walk.csv \\
                       --dbs off_rest=off_stim.csv --out P01.json

--rec MODE=FILE   one recording per mode, any mode names, at most 8.  The FIRST is the reference (use rest, OFF medication).
--dbs MODE=FILE   the same contact during DBS in that mode (repeatable).  Without it the electrode is set to the
                  population-median DBS effect and the report says so.
Files: one bipolar channel, .csv/.txt (one column) or .npy, >= 55 s, fs >= 200 Hz, same contact pair and unit throughout.
The last 30 % of every recording is held out, and the report compares the twin with it (--holdout 0 uses everything).
A mode the shared brain cannot reproduce gets its own twin file, <out>_<mode>.json.  Takes 2-4 minutes on 4 cores,
plus 2-4 minutes for every recording that is long enough to fit its beta bursts (>= 90 s in the fitted part; shorter ones get
the bursts of the first such recording).  --no-bursts skips that step.
--ensemble 8 adds 8 different twins that fit the same patient: test a controller on all of them, not on one.
"""
import argparse, json, sys, warnings; warnings.filterwarnings("ignore")
from multiprocessing import get_context
from pathlib import Path
ROOT = Path(__file__).resolve().parent; sys.path.insert(0, str(ROOT))
import numpy as np
from pdtwin.brain import *
from pdtwin import bursts as BU
from pdtwin.patient import window_spectra, aperiodic
from fit_patient import read

def play(a):
    d, mode, freq, amp, seed, sec = a; o = Brain(d).simulate([(sec, mode, freq, amp)], seed=seed); v = o["vgi"].astype(float).reshape(sec, -1)[:, -NW:]
    return o["p_beta"], np.mean([np.abs(np.fft.rfft(w - w.mean()))[:70] for w in v], 0)
def listen(a): d, m, s, hz = a; return BU.stats(Brain(d).simulate([(150, m)], seed=s)["vgi"], hz)
MIN_BURST = 1.5                                                    # minutes of signal needed to measure bursts
def add_bursts(d, B, pm):
    """B: {mode: burst statistics of the fitted part}.  Other modes get the bursts of the first one.  The electrode stays as fitted
    (retuning it afterwards did not help, scripts/43_bursts_dbs.py)."""
    T = {m: t for m, t in B.items() if m in d["modes"]}
    if T: d = fit_bursts(d, T, pm); d = copy_bursts(d, {m: next(iter(T)) for m in d["modes"] if m not in T}, pm)
    return d
def verify(d, checks, pool, seeds=5, sec=20):
    R = pool.map(play, [(d, m, f, a, 300 + s, sec) for _, m, f, a, _ in checks for s in range(seeds)], chunksize=1); out = []
    for i, (name, m, f, a, t) in enumerate(checks):
        r = R[i * seeds:(i + 1) * seeds]; pb = np.mean([x[0].mean() for x in r]); L = lambda S: np.log(smooth(S) / smooth(S).mean()); lg = np.log(t["pbw"][::2]); w5 = lambda x: np.convolve(x, np.ones(5) / 5, "valid").std()
        out.append(dict(name=name, mode=m, dbs=dict(freq=f, amp=a) if f else None, p_beta_patient=t["pb"], p_beta_twin=float(pb), error_pct=float(100 * (pb / t["pb"] - 1)), spectrum_r=float(np.corrcoef(L(np.mean([x[1] for x in r], 0)), L(t["S"][:70]))[0, 1]),
                        slow_swing_patient=float(w5(lg)), slow_swing_twin=float(np.mean([w5(np.log(x[0])) for x in r]))))
    return out
def pairs(L, what):
    out = []
    for s in L:
        if "=" not in s: sys.exit(f"--{what} needs MODE=FILE, got {s!r}")
        m, f = s.split("=", 1)
        if not Path(f).exists(): sys.exit(f"{f}: no such file")
        out.append((m, f))
    return out
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); A = ap.add_argument
    A("--id", default="patient"); A("--fs", type=float, required=True); A("--rec", action="append", required=True); A("--dbs", action="append", default=[]); A("--out", default="twin.json")
    A("--dbs-freq", type=float, default=DBS_FREQ, help="clinical DBS frequency during --dbs recordings"); A("--holdout", type=float, default=.3); A("--no-bursts", action="store_true"); A("--workers", type=int, default=4); A("--ensemble", type=int, default=0, metavar="N", help="also build N different twins that all fit this patient, <out>_e1.json ... (about 10 more minutes for 8, plus the burst step for each)"); a = ap.parse_args()
    rec, stim = pairs(a.rec, "rec"), pairs(a.dbs, "dbs"); names = [m for m, _ in rec]
    if len(set(names)) < len(names): sys.exit("each mode needs exactly one --rec")
    if len(names) > 8: sys.exit("at most 8 modes per twin")
    if a.fs < 200: sys.exit("sampling rate must be >= 200 Hz")
    if a.ensemble < 0 or a.ensemble > 12: sys.exit("--ensemble must be 0 to 12")
    if not 0 <= a.holdout <= .5: sys.exit("--holdout must be between 0 and 0.5")
    for m, _ in stim:
        if m not in names: sys.exit(f"--dbs {m}: record the same mode without DBS as well (--rec {m}=...)")
    x0, ok0 = read(rec[0][1], a.fs); off, ex = aperiodic(x0, valid=ok0)[:2]; tr, te = {}, {}
    def split(f):
        W = window_spectra(*(lambda x, ok: (x, 1000, ok))(*read(f, a.fs)))
        if len(W) < 40: sys.exit(f"{f}: too little artifact-free signal")
        k = int(round(len(W) * (1 - a.holdout))); return make_target(W[:k], off, ex), make_target(W[k + 1:] if a.holdout else W, off, ex)
    for m, f in rec: tr[m], te[m] = split(f)
    B, Bt = {}, {}
    for m, f in () if a.no_bursts else rec:
        x, ok = read(f, a.fs); x = BU.whiten(x, ex); n = int(len(x) * (1 - a.holdout)); hz = BU.peak(tr[m]["S"], FREQ)
        if ok[:n].sum() >= MIN_BURST * 60000:
            B[m] = dict(BU.stats(x[:n], hz, ok[:n]), hz=hz)
            if not a.holdout or ok[n:].sum() >= 45000: Bt[m] = BU.stats(x[n:], hz, ok[n:]) if a.holdout else B[m]
    dtr, dte = zip(*[split(f) for _, f in stim]) if stim else ((), ())
    D = [dict(mode=m, ratio=t["pb"] / tr[m]["pb"], freq=a.dbs_freq, amp=DBS_AMP, S=t["S"], S0=tr[m]["S"]) for (m, _), t in zip(stim, dtr)]
    with get_context("spawn").Pool(a.workers) as pool:
        em = load_emulator(); pm = lambda f, J: pool.map(f, J, chunksize=4); p1 = lambda f, J: pool.map(f, J, chunksize=1); print(f"fitting {len(names)} mode(s), {len(D)} DBS recording(s)", flush=True)
        d = fit_brain(tr, em, pm, dbs=D, log=lambda *s: print(*s, flush=True))
        if D: print("fitting the electrode to the DBS spectrum", flush=True); d = fit_electrode(d, D, pm)
        if B: print(f"fitting beta bursts ({', '.join(B)})", flush=True); d = add_bursts(d, B, p1)
        print("fitting the response to DBS settings", flush=True); d = fit_response(d, D, p1); d = fit_fluctuations(d, tr, pm)
        d.update(id=a.id, aperiodic=dict(offset=off, exponent=ex), held_out_fraction=a.holdout)
        ck = [(m, m, 0, 0, te[m]) for m in names] + [(m + " + DBS", m, a.dbs_freq, DBS_AMP, t) for (m, _), t in zip(stim, dte)]
        V = verify(d, ck, pool); d["separate_twins"] = {}
        for v in [v for v in V if not v["dbs"] and abs(np.log(v["p_beta_twin"] / tr[v["mode"]]["pb"])) > .15 and len(names) > 1]:      # judged on the fitted part
            m = v["mode"]; print(f"{m}: not reproduced by the shared brain, fitting a separate twin", flush=True); Dm = [x for x in D if x["mode"] == m]; q = fit_brain({m: tr[m]}, em, pm, dbs=Dm); q = fit_electrode(q, Dm, pm) if Dm else q; q = add_bursts(q, {m: B[m]} if m in B else {}, p1); q = fit_response(q, Dm, p1); q = fit_fluctuations(q, tr, pm); f = str(Path(a.out).with_suffix("")) + f"_{m}.json"
            q.update(id=f"{a.id}:{m}", aperiodic=d["aperiodic"], held_out_fraction=a.holdout, separate_twins={}, report=verify(q, [c for c in ck if c[1] == m], pool)); Brain(q).save(f); d["separate_twins"][m] = f
        if a.ensemble:
            from pdtwin.ensemble import fit_ensemble
            print(f"building {a.ensemble} alternative twins", flush=True); E = fit_ensemble(tr, em, pm, dbs=D, size=a.ensemble, log=lambda *s: print(*s, flush=True)); W = []
            for i, q in enumerate(E):
                q = fit_fluctuations(fit_response(add_bursts(q, B, p1), D, p1), tr, pm); q.update(id=f"{a.id}:e{i+1}", aperiodic=d["aperiodic"], held_out_fraction=a.holdout, separate_twins={}); q["report"] = verify(q, ck, pool, seeds=3); W.append([v["error_pct"] for v in q["report"]]); Brain(q).save(str(Path(a.out).with_suffix("")) + f"_e{i+1}.json")
            print("p_beta error on held-out data, range over the alternative twins: " + ", ".join(f"{c[0]} {min(x):+.0f} to {max(x):+.0f}%" for c, x in zip(ck, zip(*W))))
        L = pool.map(listen, [(d, m, 400 + s, B[m]["hz"]) for m in Bt for s in range(2)], chunksize=1)
    d["burst_report"] = {m: dict(patient={k: float(Bt[m][k]) for k in ("rate", "long", "dur", "minutes")}, twin={k: float(np.mean([x[k] for x in L[2 * i:2 * i + 2]])) for k in ("rate", "long", "dur")}) for i, m in enumerate(Bt)}
    d["report"] = V; Brain(d).save(a.out); e = d["electrode"]
    print(f"\n{a.id}: twin vs {'held-out' if a.holdout else 'fitted'} recording\n{'condition':24s}{'patient':>9s}{'twin':>9s}{'error':>8s}{'spectrum r':>12s}{'slow swings patient/twin':>27s}")
    for v in V: print(f"{v['name']:24s}{v['p_beta_patient']/K_HEALTHY:9.2f}{v['p_beta_twin']/K_HEALTHY:9.2f}{v['error_pct']:+7.1f}%{v['spectrum_r']:12.2f}{v['slow_swing_patient']:18.2f} / {v['slow_swing_twin']:.2f}" + ("   <- treat with caution" if abs(v["error_pct"]) > 15 else ""))
    for m, q in d["burst_report"].items(): print(f"beta bursts, {m}: mean duration {q['patient']['dur']:.0f} / {q['twin']['dur']:.0f} ms, long ones (>= 0.5 s) {q['patient']['long']:.1f} / {q['twin']['long']:.1f} per minute (patient / twin; the patient's from {q['patient']['minutes']:.1f} min)")
    print(f"(p_beta relative to the healthy model = 1)\nDBS: coverage {e['coverage']:.2f}, from {e['source']}\nsaved {a.out}" + "".join(f", {f}" for f in d["separate_twins"].values()))
if __name__ == "__main__": main()
