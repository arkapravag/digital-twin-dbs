"""Closed-loop interface to a fitted twin.

    twin = TwinPatient.from_json("twin.json", seed=1)
    obs = twin.step(freq=130, amp=1000, med=0.0)      # one 1000 ms control interval, like bgn_step
    obs["p_beta"], obs["i_rms"], obs["vgi"]
"""
import json, pickle
import numpy as np
from .model import Stepper, stim_gains, run
from .twin import apply_med, MNAMES, K_HEALTHY, summarize
from .patient import NW, FREQ, BETA

COVERAGE, SPREAD = 0.25, 0.7      # population values calibrated on real OFF/DBS pairs (scripts/13_calibrate_dbs.py)
CAL_FREQ, CAL_AMP = 130, 1000    # model amplitude taken to represent clinical DBS; response is near its plateau there

def _pb(a):
    p, g, seed, amp = a; return summarize(run(p, tmax=5500, seed=seed, freq=CAL_FREQ, amp=amp, stim_gain=g))["pb"]
def calibrate_coverage(params, ratio, position=0, spread=SPREAD, seeds=range(4000, 4010), map=map):
    """Coverage whose simulated p_beta(DBS)/p_beta(no DBS) is closest to a patient's measured `ratio`.
    Returns (coverage, ratio re-measured on independent seeds, curve)."""
    C = np.array([.1, .2, .3, .4, .5, .6, .7, .8, .9, 1.]); n = len(seeds)
    P = np.array(list(map(_pb, [(params, None, s, 0) for s in seeds] + [(params, stim_gains(c, spread, position), s, CAL_AMP) for c in C for s in seeds])))
    base = P[:n].mean(); r = np.r_[1., P[n:].reshape(len(C), n).mean(1) / base]; C = np.r_[0., C]; x = np.linspace(.05, 1, 96)
    sim = lambda c, S: np.mean(list(map(_pb, [(params, stim_gains(c, spread, position), s, CAL_AMP) for s in S])))
    for _ in range(2):                                   # refine where the curve is steep
        c = x[np.argmin(abs(np.log(np.interp(x, C, r) / ratio)))]
        if np.min(abs(C - c)) < .01: break
        o = np.argsort(np.r_[C, c]); r = np.r_[r, sim(c, seeds) / base][o]; C = np.r_[C, c][o]
    c = round(float(x[np.argmin(abs(np.log(np.interp(x, C, r) / ratio)))]), 2); S = range(9000, 9000 + n)
    got = sim(c, S) / np.mean(list(map(_pb, [(params, None, s, 0) for s in S])))      # independent seeds
    return c, float(got), dict(coverage=C.round(2).tolist(), ratio=r.round(3).tolist())

class TwinPatient:
    def __init__(self, params, med_effect=None, seed=0, burn_ms=500, coverage=COVERAGE, spread=SPREAD, position=0):
        """coverage: fraction of STN cells DBS reaches; spread: SD of log strength among them; position: which cells.
        coverage=1, spread=0 is the original model (every cell gets the full current)."""
        self.gain = stim_gains(coverage, spread, position)
        self.params, self.med_effect, self.burn = params, med_effect or dict.fromkeys(MNAMES, 0.), burn_ms; self.reset(seed)
    @classmethod
    def from_json(cls, path, **k):
        d = json.load(open(path)); return cls(d["params"], d["med_effect"], **{**({"coverage": d["dbs_coverage"]} if d.get("dbs_coverage") else {}), **k})
    @classmethod
    def from_fit(cls, pkl, id, **k):
        b = next(b for b in pickle.load(open(pkl, "rb"))["fits"] if b["id"] == id); return cls(b["params"], b["med"], **k)
    def reset(self, seed=0):
        self.sim = Stepper(seed, stim_gain=self.gain); self.sim.step(self.params, self.burn)      # discard the start-up transient
        return self
    def step(self, freq=0., amp=0., med=0., ms=1000):
        """Apply DBS (Hz, uA/cm2) and medication level (0 = OFF, 1 = the patient's recorded ON state)."""
        if ms < NW: raise ValueError(f"control interval must be >= {NW} ms to measure p_beta")
        if not 0 <= med <= 1: raise ValueError("med must be in [0, 1]")
        o = self.sim.step(apply_med(self.params, self.med_effect, med), ms, freq, amp)
        w = o["vgi"][-NW:].astype(float); o["p_beta"] = float(np.abs(np.fft.rfft(w - w.mean()))[BETA].sum() * 100)
        o["p_beta_rel"] = o["p_beta"] / K_HEALTHY; o["i_rms"] = float(np.sqrt(np.mean(self.sim.last_dbs**2)))
        o["rates_hz"] = dict(zip(("TH", "STN", "GPe", "GPi"), (o.pop("spikes") / 10 / ms * 1000).tolist())); return o
