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
import argparse, csv, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pdtwin.search import Search, reader
def show(s, note=True):
    b = s.best(); n = len(s.log); name = lambda x: f"{x['freq']} Hz / {x['amp']}" if x["amp"] else "no DBS"; print(f"best after {n} trials: {name(b)}   reward gain over no DBS {b['gain']:+.3f} (SD {b['sd']:.3f}), chance of being the best {b['p_best']:.0%}")
    print("next best: " + ", ".join(f"{name(x)} ({x['p_best']:.0%})" for x in b["others"][:3])); r = s.repeat_sd()
    if note and r and not 1 / 1.5 < r / s.noise < 1.5: print(f"note: repeated trials differ by SD {r:.2f}, the search assumes {s.noise:.2f}; consider --noise {r:.2f}")
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); g = p.add_mutually_exclusive_group(required=True); g.add_argument("--twin"); g.add_argument("--log")
    p.add_argument("--trials", type=int, default=200); p.add_argument("--mode", help="mode of the twin (default: its reference)"); p.add_argument("--baseline", type=float); p.add_argument("--max-amp", type=float); p.add_argument("--freqs", help="allowed frequencies, e.g. 130,180")
    p.add_argument("--noise", type=float, default=.11); p.add_argument("--exclude", default="", help="patients left out of the starting belief, e.g. PD1-L"); p.add_argument("--seed", type=int, default=0); p.add_argument("--out", help="write the twin's trials to this csv"); a = p.parse_args()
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
        if (i + 1) % 50 == 0 and i + 1 < a.trials: show(s, False)
    show(s)
    if a.out:
        with open(a.out, "w", newline="") as h: w = csv.writer(h); w.writerow(("freq", "amp", "p_beta")); w.writerows(L)
if __name__ == "__main__": main()
