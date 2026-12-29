"""The controller's single-twin runs of 47 (1358 trials), scored on the twin they learned on, from saved files.  usage: 53_controller_same_brain.py [mab_response | mab_swings]"""
import pickle, sys; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]
import numpy as np
X = {}
for f in sorted((ROOT / "results" / (sys.argv[1] if len(sys.argv) > 1 else "mab_response")).glob("r*.pkl")):
    z = pickle.load(open(f, "rb"))
    for h in (0, 1):
        k = z["halves"][h][z["learner"]]; r = z["reward"][:, k]
        for nm, i in (("controller", 2 + h), ("clinical", 9)): X.setdefault(nm, {}).setdefault(z["id"], []).append(r[i] - r[8])
J = {k: np.array([np.mean(v[p]) for p in sorted(v)]) for k, v in X.items()}; b = np.random.default_rng(0).integers(0, 10, (5000, 10)); ci = lambda x: f"{x.mean():+.4f} [{np.percentile(x[b].mean(1),2.5):+.4f} {np.percentile(x[b].mean(1),97.5):+.4f}] {np.sum(x>0)}/10"
print("same twin, minus everybody's setting: controller", ci(J["controller"]), "| clinical", ci(J["clinical"]), "| controller minus clinical", ci(J["controller"] - J["clinical"]), "| arms with 0 uA are included")
