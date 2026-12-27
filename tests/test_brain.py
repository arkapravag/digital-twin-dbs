"""Properties a twin must have whatever the patient: same brain across modes, additive shifts, reproducibility, continuity, unit conversion."""
import sys, json, glob, pickle; sys.path.insert(0, ".")
import numpy as np
from pdtwin.brain import *
d = pickle.load(open(sorted(glob.glob("results/brains/c1_*.pkl"))[0], "rb"))["twin"]; b = Brain(json.loads(json.dumps(d))); ref = d["reference"]; other = [m for m in b.modes if m != ref]
A = lambda m, x=0.: np.array(list(b.params(m, x).values()))
assert np.allclose(A(ref), A({other[0]: 0.})), "zero weight must be the reference"
u = lambda w: b.u + sum(v * np.array(b.modes[k]["shift"]) for k, v in w.items())
lo, hi = u({other[0]: 1}), u({other[1]: 1}); assert np.allclose(u({other[0]: 1, other[1]: 1}) - b.u, lo + hi - 2 * b.u), "shifts add"
s1 = [b.simulate([(3, ref), (3, other[0], 130, 1000)], seed=4) for _ in range(2)]; assert np.array_equal(s1[0]["vgi"], s1[1]["vgi"]), "same seed, same run"
s2 = b.simulate([(3, ref)], seed=4); assert np.array_equal(s2["vgi"], s1[0]["vgi"][:3000]), "the future must not change the past"
assert not np.array_equal(b.simulate([(3, ref)], seed=5)["vgi"], s2["vgi"])
x, y = b.session(1, drift=False), b.session(1, drift=False); assert np.array_equal(x.sim.r, np.array(d["wiring"])) and np.array_equal(x.sim.sg, y.sim.sg)
for m in b.modes: c = b.modes[m]; assert abs(b.state_for(m, c["p_beta"])) < .03 and np.all(np.diff(c["curve_logpb"]) >= 0), "slow state is centred on the patient's mean"
z = np.random.default_rng(0).standard_normal(60000); S = np.abs(np.fft.rfft(z[:57000].reshape(-1, NW), axis=1)).mean(0); f = b.lfp(z)[1500:58500]; Q = np.abs(np.fft.rfft(f.reshape(-1, NW), axis=1)).mean(0)
W = background(d["aperiodic"]["offset"], d["aperiodic"]["exponent"]) / (K_HEALTHY / BETA.sum()); k = (FREQ > 15) & (FREQ < 33); assert np.abs(np.log((Q / S)[k] / W[k])).max() < .15, "LFP conversion"
q = json.loads(json.dumps(d)); q["modes"][ref]["dyn"] = dict(sd=0., rho=.5, jitter=.3); X = [np.log(Brain(x).simulate([(25, ref)], seed=2, drift=k)["p_beta"]).std() for x, k in ((q, True), (q, False))]; assert X[0] > 1.1 * X[1], "jitter adds fast fluctuation, drift=False switches it off"
try: b.params("nonsense"); raise SystemExit("unknown mode accepted")
except KeyError: pass
print("brain ok")
