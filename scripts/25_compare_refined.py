"""Paired comparison, same patients and held-out tests: twins before (results/brains) and after refinement (results/brains_refined)."""
import glob, pickle, sys; from pathlib import Path; sys.path.insert(0, ".")
import numpy as np
from pdtwin.brain import *
P = [(pickle.load(open(f"results/brains/{Path(g).name}", "rb")), pickle.load(open(g, "rb"))) for g in sorted(glob.glob("results/brains_refined/*.pkl"))]
pb = lambda q, k, w="free": np.mean([x[0].mean() for x in q["sim"][k, w]]); tw = lambda q, k: np.mean([x[1] for x in q["sim"][k, "free"]], 0); sh = lambda S: np.log(smooth(S[:70]) / smooth(S[:70]).mean())
def show(n, a):
    a = np.array(a); d = np.abs(a[:, 1]) - np.abs(a[:, 0]); print(f" {n:34s} n={len(a):2d} |error| median {np.median(np.abs(a[:,0])):.3f} -> {np.median(np.abs(a[:,1])):.3f}  mean {np.abs(a[:,0]).mean():.3f} -> {np.abs(a[:,1]).mean():.3f}  signed {np.median(a[:,0]):+.3f} -> {np.median(a[:,1]):+.3f}  better in {(d<0).sum()}")
A = [p for p in P if p[0]["cohort"] == 1]; B = [p for p in P if p[0]["cohort"] == 2]
for k in ("off_rest", "off_hold", "off_move", "on_rest", "on_hold", "off_rest2", "on_rest2", "on_move"):
    z = [p for p in A if all((k, "free") in q["sim"] for q in p)]
    if z: show(k + " vs unseen", [[np.log(pb(q, k) / q["test"][k]["pb"]) for q in p] for p in z])
for s in ("sit", "stand", "walk"):
    if not B: break
    o, d = "off_" + s, "dbs_" + s; show(o, [[np.log(pb(q, o) / q["test"][o]["pb"]) for q in p] for p in B]); show(d + " effect", [[np.log(pb(q, d) / pb(q, o) / q["test"][d]["pb"] * q["test"][o]["pb"]) for q in p] for p in B])
    r = np.array([[np.corrcoef(sh(tw(q, d)), sh(q["test"][d]["S"]))[0, 1] for q in p] for p in B]); c = np.array([[np.sqrt(np.mean((sh(tw(q, d)) - sh(tw(q, o)) - sh(q["test"][d]["S"]) + sh(q["test"][o]["S"]))**2)) for q in p] + [np.sqrt(np.mean((sh(p[0]["test"][d]["S"]) - sh(p[0]["test"][o]["S"]))**2))] for p in B])
    print(f"   {d} spectrum r median {np.median(r[:,0]):.2f} -> {np.median(r[:,1]):.2f}, better in {(r[:,1]>r[:,0]).sum()}/{len(r)} | error of shape change (log units) {np.median(c[:,0]):.3f} -> {np.median(c[:,1]):.3f}, assuming no change {np.median(c[:,2]):.3f}")
