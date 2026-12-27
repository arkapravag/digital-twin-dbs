"""Do ensembles bracket the patient's DBS effect in postures they were not fitted on?  With 8 exchangeable members the truth should fall inside their range 7/9 = 78 % of the time.
PD30 standing is left out: its published DBS and OFF spectra are the same recording."""
import glob, pickle
import numpy as np
Z = [pickle.load(open(f, "rb")) for f in sorted(glob.glob("results/ensembles/*.pkl"))]; Q = ("sit", "stand", "walk"); R = np.log([[z["real"][q] for q in Q] for z in Z]); X = [np.log(z["posture"].mean(-1)) for z in Z]; E = np.array([x[..., 1] - x[..., 0] for x in X])
print(len(Z), "patients; members per patient", {len(z["twins"]) for z in Z})
for j, q in enumerate(Q):
    k = R[:, j] != 0; e, r, c = E[k, :, j], R[k, j], R[k, 0]; print(f" DBS {q:5s} {'(fitted)' if j == 0 else '(UNSEEN)'} inside range {np.mean((r >= e.min(1)) & (r <= e.max(1))):.0%} | error: ensemble mean {np.abs(e.mean(1) - r).mean():.3f}, one member {np.abs(e - r[:, None]).mean():.3f}, copy seated {np.abs(c - r).mean():.3f}, no effect {np.abs(r).mean():.3f} | member SD {e.std(1, ddof=1).mean():.3f}")
print(" p_beta without DBS, median error", round(float(np.median([np.abs(np.exp(x[..., 0]) / np.array([z["real_off"][q] for q in Q]) - 1) for x, z in zip(X, Z)])), 3))
M = np.array([np.log(z["dose"].mean(-1)) - x[:, 0, 0][:, None, None] for z, x in zip(Z, X)]); np.set_printoptions(precision=2, suppress=True)
print(" dose map, geometric mean over patients (rows", Z[0]["freqs"], "Hz, columns", Z[0]["amps"], "uA/cm2)\n", np.exp(M.mean((0, 1)))); print(" SD between members of a patient\n", M.std(1, ddof=1).mean(0))
