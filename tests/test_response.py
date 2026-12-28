"""Response to DBS settings: old twins unchanged, no effect without DBS, amplitude scale and 60 Hz drive act as described."""
import sys, glob, json, pickle; sys.path.insert(0, ".")
import numpy as np
from pdtwin.brain import *
d = pickle.load(open(sorted(glob.glob("results/brains_burst/c2_*.pkl"))[0], "rb"))["twin"]; m = d["reference"]
w = lambda **k: {**d, "electrode": {**d["electrode"], "response": {**RESPONSE, **k}}}; run_ = lambda q, f, a: Brain(q).simulate([(4, m, f, a)], seed=3, drift=False)["vgi"]
assert np.array_equal(run_(d, 0, 0), run_(w(), 0, 0)), "without DBS the response must not matter"
assert np.array_equal(run_(d, 130, 600), run_(w(scale=.6, drive=0.), 130, 1000)), "scale is a pure change of amplitude unit"
assert np.array_equal(run_(d, 130, 1000), run_(w(scale=1., drive=0.), 130, 1000)), "neutral response = old twin"
assert drive_gain(None, 60, 1000) == 1 and drive_gain(RESPONSE, 0, 1000) == 1 and drive_gain(RESPONSE, 60, 0) == 1
g = [drive_gain(RESPONSE, f, 1000) for f in (60, 90, 130, 180)]; assert 2 < g[0] < 2.2 and g[0] > g[1] > g[2] > g[3] and g[2] < 1.08, g
assert not np.array_equal(run_(w(drive=0.), 60, 1000), run_(w(), 60, 1000)); print("response ok")
