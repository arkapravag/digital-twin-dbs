"""Chunked simulation must equal one uninterrupted simulation; stimulation must stay periodic across chunks."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parents[1]))
import numpy as np
from pdtwin.model import *
p = {**base_params(1), "noise_sd": 8.0}
for kw in ({}, dict(freq=130, amp=1000), dict(freq=133, amp=300)):
    a = Stepper(3); A = a.step(p, 1200, **kw)["vgi"]
    b = Stepper(3); B = np.concatenate([b.step(p, m, **kw)["vgi"] for m in (100, 333, 7, 760)])
    assert np.array_equal(A, B), (kw, np.abs(A - B).max())
s = Stepper(0); d = []
for m in (100, 57, 843): s.step(p, m, freq=130, amp=500); d.append(s.last_dbs)
d = np.concatenate(d); on = np.flatnonzero((d == 500) & (np.r_[0, d[:-1]] != 500)); assert set(np.diff(on)) == {round(1000 / 130 / DT)}; assert abs(d.sum()) <= 500 * 15
print("stepper ok")
