"""Extra checks on results/brains: spectrum shape (also during DBS) against real baselines, and whether separate modes beat 'always rest'."""
import sys, glob, pickle; sys.path.insert(0, ".")
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else "results/brains"
from pdtwin.brain import *
sh = lambda S: np.log(smooth(S[:70]) / smooth(S[:70]).mean()); r = lambda a, b: np.corrcoef(sh(a), sh(b))[0, 1]; md = lambda x: f"{np.nanmedian(x):.2f} [IQR {np.nanpercentile(x,25):.2f} {np.nanpercentile(x,75):.2f}]"
Z1, Z2 = ([pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{D}/c{c}_*.pkl"))] for c in (1, 2)); tw = lambda q, k: np.mean([x[1] for x in q["sim"][k, "free"]], 0); pb = lambda q, k: np.mean([x[0].mean() for x in q["sim"][k, "free"]])
print("Cohort 1, unseen half: twin | patient's own first half | another patient's recording")
for k in ("off_rest", "off_hold", "off_move", "on_rest", "on_hold"):
    z = [q for q in Z1 if (k, "free") in q["sim"]]
    print(f" {k:9s} shape r {md([r(tw(q,k), q['test'][k]['S']) for q in z])} | {md([r(q['train'][k]['S'], q['test'][k]['S']) for q in z])} | {md([r(p['test'][k]['S'], q['test'][k]['S']) for p in z for q in z if p is not q])}"
          f" || p_beta error twin {100*np.median([abs(np.log(pb(q,k)/q['test'][k]['pb'])) for q in z]):.1f}% , always OFF rest {100*np.median([abs(np.log(q['train']['off_rest']['pb']/q['test'][k]['pb'])) for q in z]):.1f}%")
a = [(np.log(pb(q, k) / pb(q, "off_rest")), np.log(q["test"][k]["pb"] / q["test"]["off_rest"]["pb"])) for q in Z1 for k in ("off_hold", "off_move", "on_rest", "on_hold") if (k, "free") in q["sim"]]; print(f" change from OFF rest, twin vs unseen: r={np.corrcoef(np.array(a).T)[0,1]:.2f} (n={len(a)})")
print("Cohort 2 shape r: twin vs patient | patient's own no-DBS vs DBS spectrum | r of the DBS-induced CHANGE in spectrum (log ratio per frequency), twin vs patient")
ch = lambda a, b: np.log(smooth(a[:70]) / smooth(b[:70]))
for s in ("sit", "stand", "walk"):
    o, d = "off_" + s, "dbs_" + s
    print(f" {s:5s} no DBS {md([r(tw(q,o), q['test'][o]['S']) for q in Z2])}  DBS {md([r(tw(q,d), q['test'][d]['S']) for q in Z2])} | {md([r(q['test'][o]['S'], q['test'][d]['S']) for q in Z2])} | {md([np.corrcoef(ch(tw(q,d),tw(q,o)), ch(q['test'][d]['S'],q['test'][o]['S']))[0,1] for q in Z2])}")
c = np.array([q["twin"]["electrode"]["coverage"] for q in Z2]); print(f" coverage median {np.median(c):.2f}, at 0: {(c==0).sum()}, at 1: {(c==1).sum()}")
R = np.array([[np.log(q["test"]["dbs_"+s]["pb"]/q["test"]["off_"+s]["pb"]) for s in ("sit","stand","walk")] for q in Z2]); T = np.array([[np.log(pb(q,"dbs_"+s)/pb(q,"off_"+s)) for s in ("sit","stand","walk")] for q in Z2])
for i in np.argsort(-np.abs(T-R).max(1))[:7]: print(" worst", Z2[i]["id"], "cov", round(c[i],2), "real", np.exp(R[i]).round(2), "twin", np.exp(T[i]).round(2))
print(" patients whose p_beta RISES >3% seated:", (R[:,0]>.03).sum(), "| error seated there", np.abs(T-R)[R[:,0]>.03,0].round(2))
E=np.abs(T-R)
for n,j in (("stand",1),("walk",2)): print(f" {n}: mean abs error twin {E[:,j].mean():.3f} copy {np.abs(R[:,0]-R[:,j]).mean():.3f} none {np.abs(R[:,j]).mean():.3f}")
