"""Closed-loop interface to a fitted twin.

    twin = TwinPatient.from_json("twin.json", seed=1)
    obs = twin.step(freq=130, amp=1000, med=0.0)      # one 1000 ms control interval, like bgn_step
    obs["p_beta"], obs["i_rms"], obs["vgi"]
"""
import json, pickle
import numpy as np
from .model import Stepper
from .twin import apply_med, MNAMES, K_HEALTHY
from .patient import NW, FREQ, BETA

class TwinPatient:
    def __init__(self, params, med_effect=None, seed=0, burn_ms=500):
        self.params, self.med_effect, self.burn = params, med_effect or dict.fromkeys(MNAMES, 0.), burn_ms; self.reset(seed)
    @classmethod
    def from_json(cls, path, **k):
        d = json.load(open(path)); return cls(d["params"], d["med_effect"], **k)
    @classmethod
    def from_fit(cls, pkl, id, **k):
        b = next(b for b in pickle.load(open(pkl, "rb"))["fits"] if b["id"] == id); return cls(b["params"], b["med"], **k)
    def reset(self, seed=0):
        self.sim = Stepper(seed); self.sim.step(self.params, self.burn)      # discard the start-up transient
        return self
    def step(self, freq=0., amp=0., med=0., ms=1000):
        """Apply DBS (Hz, uA/cm2) and medication level (0 = OFF, 1 = the patient's recorded ON state)."""
        if ms < NW: raise ValueError(f"control interval must be >= {NW} ms to measure p_beta")
        if not 0 <= med <= 1: raise ValueError("med must be in [0, 1]")
        o = self.sim.step(apply_med(self.params, self.med_effect, med), ms, freq, amp)
        w = o["vgi"][-NW:].astype(float); o["p_beta"] = float(np.abs(np.fft.rfft(w - w.mean()))[BETA].sum() * 100)
        o["p_beta_rel"] = o["p_beta"] / K_HEALTHY; o["i_rms"] = float(np.sqrt(np.mean(self.sim.last_dbs**2)))
        o["rates_hz"] = dict(zip(("TH", "STN", "GPe", "GPi"), (o.pop("spikes") / 10 / ms * 1000).tolist())); return o
