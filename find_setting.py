#!/usr/bin/env python3
"""Find a good DBS setting in few trials, starting from what worked in other patients' twins.

On a twin (runs the whole search, about 30 s for 200 one-second trials):
  python3 find_setting.py --twin P01.json --trials 200 --out search.csv

From readings (one step at a time: prints the best setting so far and the next one to try):
  python3 find_setting.py --log trials.csv --baseline 1.03 --max-amp 1000
  trials.csv has the columns freq,amp,p_beta; use amp 0 for no DBS.  A file with only the header gives the first setting to try.
  --baseline is this brain's mean p_beta without DBS, in the same unit as the file; --max-amp is required here.

RESEARCH ONLY.  Amplitudes are the model's uA/cm2.  There is no validated conversion to a patient's mA or V, the starting belief comes from simulations,
and beta is not symptoms: this is not a tool for programming a patient's stimulator.
"""
import argparse, csv, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pdtwin.search import Search, reader
def show(s):
    b = s.best(); n = len(s.log); name = lambda x: f"{x['freq']} Hz / {x['amp']}" if x["amp"] else "no DBS"; print(f"best after {n} trials: {name(b)}   estimated reward gain over no DBS {b['gain']:+.3f} (SD {b['sd']:.3f}), chance of being the best {b['p_best']:.0%}")
    print("next best: " + ", ".join(f"{name(x)} ({x['p_best']:.0%})" for x in b["others"][:3]) + f"   (trial noise {s.noise:.2f})")
def steady(a):
    from pdtwin.brain import Brain
    d, m, f, x, seed = a; return float(Brain(d).simulate([(2, m, f, x), (20, m, f, x)], seed=seed)["p_beta"][2:].mean())
def check(s, d, m, runs=8):
    """Best setting against no DBS and clinical DBS in separate 20 s runs: single seconds right after a change of setting misjudge the size of the effect."""
    from multiprocessing import get_context
    import numpy as np
    b = s.best(); S = list(dict.fromkeys([(130, 0), (130, 1000), (b["freq"], b["amp"])]))
    with get_context("spawn").Pool(min(4, os.cpu_count() or 1)) as p: R = np.array(p.map(steady, [(d, m, *x, 900000 + i) for x in S for i in range(runs)], chunksize=1)).reshape(len(S), runs)
    W = np.array([[s.reward(s.index(*x), v) for v in r] for x, r in zip(S, R)]); g = W - W[0]; se = lambda x: x.std(ddof=1) / len(x)**.5
    print(f"checked in {runs} separate runs of 20 s each, against no DBS (+- standard error):")
    for x, r, v in zip(S[1:], R[1:], g[1:]): print(f"  {x[0]} Hz / {x[1]}{' (clinical)' if x == (130, 1000) else ''}: reward {v.mean():+.3f} +- {se(v):.3f}, p_beta x{r.mean() / R[0].mean():.2f}")
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); g = p.add_mutually_exclusive_group(required=True); g.add_argument("--twin"); g.add_argument("--log")
    p.add_argument("--trials", type=int, default=200); p.add_argument("--mode", help="mode of the twin (default: its reference)"); p.add_argument("--baseline", type=float); p.add_argument("--max-amp", type=float); p.add_argument("--freqs", help="allowed frequencies, e.g. 130,180")
    p.add_argument("--noise", type=float, help="SD of the reward of one trial (default: learned from repeated trials)"); p.add_argument("--exclude", default="", help="patients left out of the starting belief, e.g. PD1-L"); p.add_argument("--seed", type=int, default=0); p.add_argument("--no-check", action="store_true", help="skip the separate runs that measure the gain of the final choice"); p.add_argument("--out", help="write the twin's trials to this csv"); a = p.parse_args()
    kw = dict(exclude=[x for x in a.exclude.split(",") if x], max_amp=a.max_amp, freqs=[int(x) for x in a.freqs.split(",")] if a.freqs else None, noise=a.noise)
    if a.log:
        if a.max_amp is None or not a.baseline or a.baseline <= 0: p.error("--log needs --max-amp and a positive --baseline")
        R = [(int(float(r["freq"] or 0)), int(float(r["amp"])), float(r["p_beta"])) for r in csv.DictReader(open(a.log))]; s = Search(baseline=a.baseline, seed=[a.seed, len(R)], **kw)
        for r in R: s.add(*r)
        show(s); f, x = s.suggest(); print("try next:", f"{f} Hz / {x}" if x else "no DBS"); print("Research only: model units (uA/cm2), simulated starting belief, not for programming a stimulator."); return
    from pdtwin.brain import Brain
    b = Brain.load(a.twin); m = a.mode or b.d["reference"]; s = Search(seed=a.seed, **kw); q = b.session(seed=a.seed); q.step(2000, m); read = reader(q, m); L = []
    for i in range(a.trials):
        f, x = s.suggest(); y = read(f, x); s.add(f, x, y); L.append((f, x, y))
        if (i + 1) % 50 == 0 and i + 1 < a.trials: show(s)
    show(s)
    if a.out:
        with open(a.out, "w", newline="") as h: w = csv.writer(h); w.writerow(("freq", "amp", "p_beta")); w.writerows(L)
    if not a.no_check: check(s, b.d, m)
if __name__ == "__main__": main()
