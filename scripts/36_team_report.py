"""Scores on twins the controller never saw (patients are the unit).  usage: 36_team_report.py [results/mab_team]"""
import sys, glob, pickle; import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else "results/mab_team"; Z = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(D + "/*.pkl"))]; ids = sorted({z["id"] for z in Z}); rng = np.random.default_rng(0); b = rng.integers(0, len(ids), (5000, len(ids)))
KIND = dict(team=(0, 1), single=(2, 3), coarse=(4, 5), everybody=(6, 6), clinical=(7, 7), low=(8, 8), off=(9, 9)); G, B, S = {}, {}, {}
for k, ix in KIND.items():
    g = {p: [] for p in ids}; r = {p: [] for p in ids}; s = {p: [] for p in ids}
    for z in Z:
        P = z["pb"].mean(-1)
        for h in (0, 1):
            o = list(z["halves"][1 - h]); j = ix[h]; g[z["id"]].append((z["reward"][j, o] - z["reward"][9, o]).mean()); r[z["id"]].append(np.log(P[j, o] / P[9, o]).mean())
            me = list(z["halves"][h]) if k in ("team", "coarse") else [z["halves"][h][z["learner"]]]; s[z["id"]].append((z["reward"][j, me] - z["reward"][9, me]).mean())
    G[k], B[k], S[k] = (np.array([np.mean(x[p]) for p in ids]) for x in (g, r, s))
ci = lambda x: f"{x.mean():+.4f}  95% CI [{np.percentile(x[b].mean(1),2.5):+.4f} {np.percentile(x[b].mean(1),97.5):+.4f}]  better in {np.mean(x>0):.0%} of patients"
A = np.array([z["arms"][:4] for z in Z]); print(f"{len(Z)} rounds, {len(ids)} patients\nruns that chose 0 uA: team {np.sum(A[:,:2,1]==0)}, single {np.sum(A[:,2:,1]==0)} of {2*len(Z)} each; median setting team {np.median(A[:,:2],(0,1))}, single {np.median(A[:,2:],(0,1))}; everybody {sorted({z['arms'][6] for z in Z})}")
print("gain over no DBS, unseen twins"); [print(f"  {k:10s}{ci(G[k])}   p_beta ratio {np.exp(B[k].mean()):.3f}") for k in KIND if k != "off"]
print("differences, unseen twins"); [print(f"  {x:7s}- {y:10s}{ci(G[x]-G[y])}") for x, y in (("team", "single"), ("team", "clinical"), ("single", "clinical"), ("team", "low"), ("team", "everybody"), ("single", "everybody"), ("team", "coarse"), ("clinical", "low"))]
print("gain lost going from the learning twins to unseen twins"); [print(f"  {k:10s}{ci(S[k]-G[k])}") for k in ("team", "single")]
print("per patient: gain on unseen twins"); print(" " * 9 + "".join(f"{k:>11s}" for k in KIND if k != "off"))
for i, p in enumerate(ids): print(f"  {p:7s}" + "".join(f"{G[k][i]:+11.3f}" for k in KIND if k != "off"), [z["arms"][:4] for z in Z if z["id"] == p])
