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

def _ratio(a):
    p, g, seed = a; pb = []
    for amp in (0, CAL_AMP):
        o = run(p, tmax=5500, seed=seed, freq=CAL_FREQ, amp=amp, stim_gain=g); pb.append(summarize(o)["pb"])
    return pb
def calibrate_coverage(params, ratio, position=0, spread=SPREAD, seeds=range(4000, 4004), map=map):
    """Coverage whose simulated p_beta(DBS)/p_beta(no DBS) is closest to a patient's measured `ratio`."""
    C = [.05, .1, .15, .2, .25, .3, .4, .5, .6, .7, .85, 1.]; n = len(seeds)
    R = np.array(list(map(_ratio, [(params, stim_gains(c, spread, position), s) for c in C for s in seeds]))).reshape(len(C), n, 2).mean(1)
    r = R[:, 1] / R[:, 0]; q = np.polyval(np.polyfit(C, np.log(r), 2), C); k = int(np.argmin(abs(q - np.log(ratio))))   # smooth over seed noise
    return C[k], float(np.exp(q[k]))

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
