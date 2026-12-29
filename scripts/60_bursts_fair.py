"""Bursts of the twins again (42), each twin with its own noise seeds, for the old fluctuation rule and the new one (59), against the unseen half.
usage: 60_bursts_fair.py run | report"""
import sys, pickle, importlib; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]; from multiprocessing import get_context
import numpy as np
S59, S42 = importlib.import_module("59_slow_swings"), importlib.import_module("42_bursts"); OUT = S59.OUT / "bursts.pkl"
def run():
    N = pickle.load(open(S59.OUT / "fit.pkl", "rb"))["twins"]; J = []
    for i, f in enumerate(S59.F):
        z = pickle.load(open(f, "rb"))
        for j, m in enumerate(z["train"]):
            for w, d in (("old", z["twin"]), ("new", N[f.name])): J += [((w, f.name, m, s), (d, m, 20000 + 100 * i + 10 * j + s, z["train"][m]["hz"])) for s in range(3)]
    with get_context("spawn").Pool(4) as p: R = p.map(S42.long, [j[1] for j in J], chunksize=1)
    pickle.dump({j[0]: r for j, r in zip(J, R)}, open(OUT, "wb"))
def report():
    R = pickle.load(open(OUT, "rb"))
    for m in ("off_rest", "on_rest"):
        Z = [(f.name, z) for f in S59.F for z in [pickle.load(open(f, "rb"))] if m in z["train"]]; T = {"patient, unseen half": [z["test"][m] for _, z in Z], "patient, fitted half": [z["train"][m] for _, z in Z], **{f"twin, {w} rule": [{k: np.mean([R[w, n, m, s][k] for s in range(3)]) for k in ("long", "dur", "cv")} for n, _ in Z] for w in ("old", "new")}}; print(m, len(Z)); ref = T["patient, unseen half"]
        for n, t in T.items(): print(f"  {n:22s}", " | ".join(f"{k} {np.mean([x[k] for x in t]):.2f} (r {np.corrcoef([x[k] for x in t], [x[k] for x in ref])[0,1]:+.2f}, error {np.mean([abs(x[k]-y[k]) for x, y in zip(t, ref)]):.2f})" for k in ("long", "dur", "cv")))
if __name__ == "__main__": dict(run=run, report=report)[sys.argv[1]]()
