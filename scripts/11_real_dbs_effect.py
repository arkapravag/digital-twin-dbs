"""Real STN p_beta change with DBS and levodopa, from zenodo 19371521 (Scafa, de Seta et al. 2026; CC-BY 4.0).
usage: 11_real_dbs_effect.py <folder with PSDperState_*.mat> ; seated posture, whitened by the OFF 1/f fit."""
import sys, glob, os, numpy as np, scipy.io as sio
D = sys.argv[1]; out = {}
def pb(p, ref):
    a = {}
    for s in ("LEFT", "RIGHT"):
        try: q, r = p["Fo"]["fooof_sit"][s], ref["Fo"]["fooof_sit"][s]; f = np.asarray(q["F"], float)
        except Exception: continue
        if f.size < 10: continue
        k = (f >= 13) & (f <= 35); x = 10**((np.asarray(q["aperiodic"]) + q["periodic"] - r["aperiodic"])[k] / 2)
        if np.isfinite(x).all(): a[s] = x.mean()
    return a
for c in ("DBS", "LDOPA", "ON"):
    R = []
    for g in sorted(glob.glob(f"{D}/PSDperState_PD*_{c}.mat")):
        o = g.replace(f"_{c}.mat", "_OFF.mat")
        if not os.path.exists(o): continue
        L = lambda z: sio.loadmat(z, simplify_cells=True); off = L(o); a, b = pb(L(g), off), pb(off, off)
        R += [a[s] / b[s] for s in a if s in b]
    out[c] = R = np.array(R); print(f"{c:6s} / OFF  n={len(R)} hemispheres  p_beta ratio median {np.median(R):.2f} IQR [{np.percentile(R,25):.2f},{np.percentile(R,75):.2f}] range {R.min():.2f}-{R.max():.2f}  reduced in {np.mean(R<1):.0%}")
np.savez("results/real_dbs.npz", **out)
