"""What did the controller learn?  Its choice, re-measured with fresh seeds on the twin it learned on, on the patient's OTHER twins, and against simple alternatives.
usage: 33_mab_report.py CONTROLLER_DIR [results/mab]"""
import glob, pickle, sys; sys.path[:0] = [".", "scripts", sys.argv[1]]; import importlib
import numpy as np, helpers as H
C = importlib.import_module("31_run_mab").cost; D = sys.argv[2] if len(sys.argv) > 2 else "results/mab"; Z = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(D + "/*.pkl"))]; rows = []
for z in Z:
    W = z["reward"]; n = len(z["runs"]); off = W[n]; e = pickle.load(open(f"results/ensembles/c2_{z['id']}.pkl", "rb"))
    G = -.7 * (e["dose"].mean(-1) - 33178) / (234149 - 33178) + np.array([[C(f, a, H) for a in e["amps"]] for f in e["freqs"]]); m = np.array([[G[[k for k in range(len(G)) if k != i]].mean(0)[ix] for ix in [np.unravel_index(G[i].argmax(), G[i].shape)]][0] for i in range(n)])
    for i, r in enumerate(z["runs"]):
        o = [k for k in range(W.shape[1]) if k != i]; h = r["hist"]; f, a = z["arms"][i]; sel = (h[:, 0] == f) & (h[:, 1] == a)
        rows.append([h[sel, 4].mean(), W[i, i], off[i], (W[i] - off)[o].mean(), W[-1, i] - off[i], (W[-1] - off)[o].mean(), np.exp(np.log(z["pb"][i, i].mean() / z["pb"][n, i].mean())), np.exp(np.log(z["pb"][-1, i].mean() / z["pb"][n, i].mean())), f, a, sel.sum(), h[-300:, 4].mean(), len(h)])
    print(z["id"], "choices", [tuple(int(x) for x in a) for a in z["arms"][:n]], "| true reward gain over no DBS, own twin", np.round([W[i, i] - off[i] for i in range(n)], 3), "| p_beta ratio", np.round([z["pb"][i, i].mean() / z["pb"][n, i].mean() for i in range(n)], 2))
R = np.array(rows); s = lambda x: f"{x.mean():+.3f} (SE {x.std(ddof=1)/len(x)**.5:.3f}, {np.mean(x>0):.0%} positive)"
print(f"\n{len(R)} controller runs, {len(Z)} patients, {R[:,-1].mean():.0f} one-second trials each. Reward gain over no DBS:")
print(" what the controller believes (its own average)  ", s(R[:, 0] - R[:, 2])); print(" true value on the twin it learned on            ", s(R[:, 1] - R[:, 2])); print(" same setting on the patient's other twins       ", s(R[:, 3]))
print(" fixed clinical 130 Hz / 1000 uA/cm2             ", s(R[:, 4])); print(" controller minus clinical, own twin             ", s(R[:, 1] - R[:, 2] - R[:, 4])); print(" optimism: believed minus true                   ", s(R[:, 0] - R[:, 1]))
print(f" p_beta relative to no DBS: controller {np.median(R[:,6]):.2f}, clinical {np.median(R[:,7]):.2f} | amplitude median {np.median(R[:,9]):.0f}, frequency median {np.median(R[:,8]):.0f}, trials of the winner {np.median(R[:,10]):.0f}")
if "own_reward" in Z[0]:                                  # 8 fresh seeds per setting on the twin the controller learned on; patients are the unit
    O = np.array([z["own_reward"] for z in Z]); B = np.array([z["own_pb"].mean(-1) for z in Z]); b = np.random.default_rng(0).integers(0, len(Z), (5000, len(Z)))
    ci = lambda x: f"{x.mean():+.4f}  95% CI [{np.percentile(x.mean(1)[b].mean(1),2.5):+.4f} {np.percentile(x.mean(1)[b].mean(1),97.5):+.4f}], wins {np.mean(x>0):.0%}"
    for j, n in ((1, "best of 24 coarse settings"), (2, "clinical 130/1000"), (3, "low dose 130/250")): print(f" controller minus {n:27s}", ci(O[:, :, 0] - O[:, :, j]))
    print(" p_beta relative to no DBS: controller, best coarse, clinical, low dose", np.exp(np.log(B[:, :, :4] / B[:, :, 4:]).mean((0, 1))).round(3))
