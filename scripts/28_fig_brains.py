"""figures/brains.png: held-out accuracy per mode, and DBS effect in postures the twin was not fitted on."""
import glob, pickle, sys; sys.path.insert(0, ".")
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pdtwin.brain import *
pb = lambda q, k: np.mean([x[0].mean() for x in q["sim"][k, "free"]]); L = lambda p: [pickle.load(open(f, "rb")) for f in sorted(glob.glob(p))]; A, B = L("results/brains/c1_*.pkl"), L("results/brains_refined/c2_*.pkl")
INK, MUT, C = "#222222", "#6b6b6b", "#2a78d6"; plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUT, "ytick.color": INK, "axes.edgecolor": "#bbbbbb"})
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.9), layout="constrained", gridspec_kw=dict(width_ratios=[1.35, 1, 1])); M = [("off_rest", "Rest, OFF"), ("off_hold", "Hold, OFF"), ("off_move", "Move, OFF"), ("on_rest", "Rest, ON"), ("on_hold", "Hold, ON"), ("off_rest2", "Later rest, OFF"), ("on_rest2", "Later rest, ON"), ("on_move", "Move, ON (never fitted)")]
for i, (k, n) in enumerate(M):
    z = [q for q in A if (k, "free") in q["sim"]]; e = 100 * np.abs([np.log(pb(q, k) / q["test"][k]["pb"]) for q in z]); a, m, b = np.percentile(e, [25, 50, 75]); ax[0].plot([a, b], [i, i], color=C, lw=2, solid_capstyle="round"); ax[0].plot(m, i, "o", color=C, ms=8, mec="white", mew=1.5, label="Twin (median, IQR)" if i == 0 else None)
    if k != "on_move": ax[0].plot(np.median(100 * np.abs([np.log(q["train"][k.replace("2", "")]["pb"] / q["test"][k]["pb"]) for q in z])), i, "D", color=MUT, ms=6, mfc="white", label="Patient's own fitted recording" if i == 0 else None)
ax[0].set(yticks=range(len(M)), yticklabels=[n for _, n in M], xlabel="p_beta error on unseen data (%)", xlim=(0, None)); ax[0].invert_yaxis(); ax[0].set_title("Modes, 20 patients", loc="left", fontsize=10); fig.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=8, loc="outside lower left", ncols=2)
for x, s, n in ((ax[1], "stand", "standing"), (ax[2], "walk", "walking")):
    r = np.array([q["test"]["dbs_" + s]["pb"] / q["test"]["off_" + s]["pb"] for q in B]); t = np.array([pb(q, "dbs_" + s) / pb(q, "off_" + s) for q in B]); r, t = r[r != 1], t[r != 1];  # PD30 standing: same recording twice in the published data
    lim = (.3, 1.4); x.plot(lim, lim, color="#bbbbbb", lw=1, zorder=0); x.plot(r, t, "o", color=C, ms=8, mec="white", mew=1.5); assert min(r.min(), t.min()) > lim[0] and max(r.max(), t.max()) < lim[1], (r.min(), t.min(), r.max(), t.max())
    x.set(xlim=lim, ylim=lim, xlabel="Patient: p_beta DBS / no DBS", aspect="equal"); x.set_title(f"DBS while {n} (fitted seated only)\nr = {np.corrcoef(np.log(r), np.log(t))[0,1]:.2f}, {len(r)} hemispheres", loc="left", fontsize=10)
ax[1].set_ylabel("Twin: p_beta DBS / no DBS")
for x in ax: x.spines[["top", "right"]].set_visible(False); x.grid(color="#eeeeee", lw=.8); x.set_axisbelow(True)
fig.savefig("figures/brains.png", dpi=170)
