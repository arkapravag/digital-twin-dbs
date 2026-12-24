"""Figures for the README from results/*.pkl"""
import sys, pickle, os; sys.path.insert(0, ".")
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pdtwin.twin import *
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 160})
OFFC, ONC, TW = "#c2452d", "#2d6fa8", "#222222"
V = pickle.load(open("results/val_main.pkl", "rb")); f = FREQ[BETA]
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.5))
for a, ses, t in ((ax[0], "fit", "Recording used for fitting"), (ax[1], "test", "Second recording, never seen")):
    for st, c in (("OFF", OFFC), ("ON", ONC)):
        r = [v for v in V if v["state"] == st and ses in v]; a.scatter([v[ses] / K_HEALTHY for v in r], [v["sim"] / K_HEALTHY for v in r], s=16, c=c, label=f"{st} medication", alpha=.8)
    a.plot([.3, 3.3], [.3, 3.3], c="gray", lw=.8); a.set(xscale="log", yscale="log", title=t, xlabel="patient p_beta (× healthy model)", ylabel="twin p_beta (× healthy model)")
    for x in (a.xaxis, a.yaxis): x.set_major_locator(plt.FixedLocator([.3, .5, 1, 2, 3])); x.set_major_formatter("{x:g}"); x.set_minor_formatter("")
ax[0].legend(frameon=False)
d = {(v["id"], v["state"]): v for v in V}; I = [i for i, s in d if s == "OFF" and "test" in d[i, "OFF"] and "test" in d.get((i, "ON"), {})]
ax[2].scatter([d[i, "ON"]["test"] / d[i, "OFF"]["test"] for i in I], [d[i, "ON"]["sim"] / d[i, "OFF"]["sim"] for i in I], s=16, c=TW, alpha=.8); ax[2].plot([.4, 1.3], [.4, 1.3], c="gray", lw=.8)
ax[2].set(title="Medication effect, unseen recording", xlabel="patient ON / OFF p_beta", ylabel="twin ON / OFF p_beta"); plt.tight_layout(); plt.savefig("figures/pbeta_match.png"); plt.close()
ids = [v["id"] for v in V if v["state"] == "OFF"]; fig, ax = plt.subplots(5, 8, figsize=(15, 8.5), sharex=True)
for a, i in zip(ax.ravel(), ids):
    for st, c in (("OFF", OFFC), ("ON", ONC)):
        v = d[i, st]
        if "fit_S" in v: a.plot(f, smooth(v["fit_S"]) / 1e3, c=c, lw=1.4); a.plot(f, smooth(v["S"]) / 1e3, c=c, lw=1.2, ls=(0, (2, 1.5)))
    a.set_title(i, fontsize=8); a.set_ylim(0)
fig.supxlabel("Hz"); fig.supylabel("whitened |FFT| (model units / 1000)"); fig.suptitle("Beta spectra: patient (solid) and twin (dashed), OFF red, ON blue"); plt.tight_layout(); plt.savefig("figures/spectra.png"); plt.close()
D = np.load("results/dbs_main.npz"); C = D["cond"]; G = D["gpi"]; r = G / G[:, :1]; k = [j for j in range(len(C)) if C[j][0] == 130]
fig, ax = plt.subplots(figsize=(4.6, 3.3)); x = np.arange(len(k)); ax.plot(x, r[:-1, k].T, c="gray", lw=.5, alpha=.5); ax.plot(x, np.median(r[:-1, k], 0), c=TW, lw=2, label="twins, original DBS"); ax.plot(x, r[-1, k], c="#d08c1d", lw=1.6, label="default model, pd = 1")
q = np.load("results/real_dbs.npz")["DBS"]; ax.axhspan(*np.percentile(q, [25, 75]), color=ONC, alpha=.2, lw=0); ax.axhline(np.median(q), c=ONC, lw=1.4, label="real patients, clinical DBS")
n = np.load("results/dbs_calibrated_response.npz"); lab = [int(C[j][1]) for j in k]; m = [i for i, c in enumerate(n["cond"]) if c[0] == 130]; ax.plot([lab.index(int(n["cond"][i][1])) for i in m], np.median(n["ratio"][:, m], 0), c="#2c8a4b", lw=2.2, marker="o", ms=3, label="twins, calibrated DBS")
ax.set(xticks=x, ylabel="p_beta relative to no DBS", xlabel="DBS amplitude at 130 Hz (µA/cm²)"); ax.set_xticklabels([C[j][1] for j in k], rotation=45); ax.legend(frameon=False); plt.tight_layout(); plt.savefig("figures/dbs_response.png"); plt.close()
R = dict(pickle.load(open("results/closedloop_main.pkl", "rb"))); i = "iDpl28-L" if "iDpl28-L" in R else list(R)[0]; fig, ax = plt.subplots(2, 1, figsize=(6, 3.6), sharex=True)
for m, c in (("none", "#999999"), ("continuous", ONC), ("adaptive", OFFC)): ax[0].plot(R[i][m][0], c=c, label=m, lw=1.3); ax[1].plot(R[i][m][1], c=c, lw=1.3)
ax[0].axvline(19.5, c="k", lw=.7, ls=":"); ax[0].text(20, ax[0].get_ylim()[1] * .92, "medication ON", fontsize=8); ax[0].legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.3)); ax[0].set_ylabel("p_beta\n(× healthy)"); ax[1].set(ylabel="rms current", xlabel="control step (1 s)")
plt.tight_layout(); plt.savefig("figures/closed_loop.png"); plt.close()
