"""Paired OFF / DBS spectra per hemisphere for 13_calibrate_dbs.py, from zenodo 19371521 (CC-BY 4.0).
usage: 11b_real_dbs_spectra.py <folder with PSDperState_*.mat> ; seated, amplitude relative to the OFF 1/f fit."""
import sys, re, glob, pickle, numpy as np, scipy.io as sio
D = sys.argv[1]; fr = np.arange(476) / .95; out = []
def spec(z, s, ref=None):
    q = z["Fo"]["fooof_sit"][s]; ap = np.asarray(q["aperiodic"], float) if ref is None else ref
    return ap, np.interp(fr[:70], q["F"], 10**((q["aperiodic"] + q["periodic"] - ap) / 2))
for g in sorted(glob.glob(D + "/*_DBS.mat")):
    o, d = (sio.loadmat(p, simplify_cells=True) for p in (g.replace("_DBS", "_OFF"), g)); i = re.search(r"PD\d+", g)[0]
    for s in ("LEFT", "RIGHT"):
        ap, a = spec(o, s); out.append(dict(id=f"{i}-{s[0]}", OFF=a, DBS=spec(d, s, ap)[1]))
pickle.dump(out, open("results/real_dbs_spectra.pkl", "wb")); print(len(out), "hemispheres")
