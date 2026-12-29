"""Write pdtwin/dbs_prior.json, the starting belief of pdtwin/search.py: rewards of the 25 settings on all 80 twins (50).   usage: 58_make_prior.py CONTROLLER_DIR"""
import sys, json, pickle, importlib; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), sys.argv[1]]
import numpy as np, helpers as H
B = importlib.import_module("44_bursty_mab"); B.M.no_free_gap(H); P = {f.stem[3:]: pickle.load(open(f, "rb")).mean(-1) for f in sorted((ROOT / "results/prior_search").glob("c2_*.pkl"))}
json.dump(dict(source="simulated twins of 10 patients, 8 each; not patient measurements", grid=B.GRID, cost=[float(B.M.R31.cost(*a, H)) for a in B.GRID], p_beta_off=float(np.mean([p[0] for p in P.values()])), reward={k: [[round(float(B.M.reward(x, a, H)), 6) for x, a in zip(t, B.GRID)] for t in p.T] for k, p in P.items()}), open(ROOT / "pdtwin/dbs_prior.json", "w"))
