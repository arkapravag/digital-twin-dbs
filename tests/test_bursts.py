"""Burst input: same current whatever the chunk size, right share of time, and no effect on twins without it or with bursts=False."""
import sys, json, pickle; sys.path.insert(0, ".")
import numpy as np
from pdtwin.brain import *
from pdtwin import bursts as BU
b = dict(hz=20., amp=6., dur=.5, gap=1.5, x0=0.); a, c = BU.Train(3), BU.Train(3); x = a.step(b, 3_000_000); y = np.concatenate([c.step(b, 100_000) for _ in range(30)]); assert np.array_equal(x, y), "chunks must not matter"
assert abs(x).max() <= 6. and abs((BU.Train(1).step(b, 60_000_000) != 0).mean() - .25) < .06, "on dur/(dur+gap) of the time"
t = np.arange(120_000) / 1000; z = np.random.default_rng(0).standard_normal(len(t)); on = (t % 3) < .8; s = BU.stats(z + 3 * on * np.sin(2 * np.pi * 20 * t), 20.); assert 18 <= s["long"] <= 21 and s["dur"] > 400, "long bursts are counted"
d = pickle.load(open("results/brains_burst/c1_gNX5yb-L.pkl", "rb"))["twin"]; m = d["reference"]; q = json.loads(json.dumps(d))
for M in q["modes"].values(): M.pop("burst", None)
r = lambda e, **k: Brain(e, **k).simulate([(4, m)], seed=1)["vgi"]
assert "burst" in d["modes"][m] and np.array_equal(r(d, bursts=False), r(q)), "bursts=False equals a twin without them"
assert not np.array_equal(r(d), r(q)); print("bursts ok")
