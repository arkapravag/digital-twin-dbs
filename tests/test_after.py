"""After-effect of DBS: nothing changes without DBS, under constant DBS, or where DBS does not lower beta; after DBS stops the suppression fades with tau."""
import sys, glob, pickle; sys.path.insert(0, ".")
import numpy as np
from pdtwin.brain import *
d = pickle.load(open("results/mab_swings/twins/c2_PD21-L.pkl", "rb"))["twins"][0]; m = d["reference"]
w = lambda **k: {**d, "electrode": {**d["electrode"], "after": {**AFTER, "effect": -.4, **k}}}; run_ = lambda q, S: Brain(q).simulate(S, seed=3, drift=False)["vgi"]
assert np.array_equal(run_(d, [(3, m)]), run_(w(), [(3, m)])), "no DBS: no change"
assert np.array_equal(run_(d, [(4, m, 130, 1000)]), run_(w(), [(4, m, 130, 1000)])), "constant DBS: no change"
S = [(3, m, 130, 1000), (4, m)]; a, b = run_(d, S), run_(w(), S); assert np.array_equal(a[:3000], b[:3000]) and not np.array_equal(a[3000:], b[3000:]), "only the time after DBS changes"
assert np.array_equal(a, run_(w(effect=.1), S)), "DBS that raises beta leaves nothing behind"
s = Brain(w()).session(0); q = []
for t in range(200): s.after({m: 1.}, 0., 130 if t < 80 else 0, 1000, .25); q.append(s.left)      # 20 s on, 30 s off
assert abs(q[79] + .4) < 1e-6 and abs(q[99] / -.4 - np.exp(-1)) < .01 and abs(q[-1]) < .002, "1/e of it is left after tau = 5 s"
assert dbs_depth(130, 1000) == 1 and dbs_depth(0, 1000) == dbs_depth(130, 0) == dbs_depth(55, 1000) == 0 and dbs_depth(130, 500) < 1 < dbs_depth(180, 1000)
f = lambda q: np.mean([np.log(Brain(q).simulate([(6, m, 130, 1000), (3, m)], seed=20 + i, drift=False)["p_beta"][6:]).mean() for i in range(6)]); assert f(w()) < f(d) - .1, "beta is still low in the 3 s after DBS"; print("after-effect ok")
