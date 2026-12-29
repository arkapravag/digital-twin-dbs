"""Short search for a good DBS setting on one brain, starting from what worked in other patients' twins (Thompson sampling with a Gaussian belief).

  s = Search(); f, a = s.suggest(); s.add(f, a, p_beta); ...; s.best()

The belief covers the rewards of 25 settings plus one unknown offset of this brain.  Reward = the controller's: -0.7 x normalised p_beta, minus the cost of the current,
plus a small term for the gap between pulses.  Amplitudes are the MODEL's uA/cm2; no validated conversion to a patient's mA or V exists.
"""
import json
from pathlib import Path
import numpy as np
PRIOR = Path(__file__).with_name("dbs_prior.json"); PB0, PB1 = 33178, 234149                    # p_beta limits of the controller's reward

class Search:
    def __init__(self, prior=PRIOR, exclude=(), max_amp=None, freqs=None, noise=.11, baseline=None, seed=0):
        """exclude: ids of patients left out of the prior.  max_amp, freqs: limits on what may be suggested (0 = no DBS is always allowed).
        noise: SD of the reward of one trial.  baseline: this brain's p_beta without DBS, needed only when p_beta is not in the twins' units."""
        z = json.load(open(prior)) if not isinstance(prior, dict) else prior; self.grid = [tuple(g) for g in z["grid"]]; self.cost = np.array(z["cost"]); n = len(self.grid)
        bad = set(exclude) - set(z["reward"]); assert not bad, f"not in the prior: {sorted(bad)}; it has {sorted(z['reward'])}"
        X = np.concatenate([np.array(v) for k, v in z["reward"].items() if k not in exclude]); X = X - X.mean(1, keepdims=True); self.mu, C = X.mean(0), np.cov(X.T) + 1e-6 * np.eye(n)
        self.P = np.zeros((n + 1, n + 1)); self.P[:n, :n] = np.linalg.inv(C); self.P[n, n] = 1e-2; self.r = self.P @ np.r_[self.mu, 0.]; self.noise, self.rng, self.log = noise, np.random.default_rng(seed), []
        self.scale = 1. if baseline is None else z["p_beta_off"] / baseline
        self.ok = np.array([a == 0 or ((max_amp is None or a <= max_amp) and (freqs is None or f in freqs)) for f, a in self.grid]); assert self.ok.sum() > 1, "the limits leave no DBS setting"
    def index(self, freq, amp):
        if not amp: return next(i for i, g in enumerate(self.grid) if not g[1])
        if (freq, amp) not in self.grid: raise ValueError(f"{freq} Hz / {amp} is not one of the settings: {self.grid}")
        return self.grid.index((freq, amp))
    def belief(self): S = np.linalg.inv(self.P); S = (S + S.T) / 2; return S @ self.r, S
    def suggest(self):
        """Setting to try next: the best one in a random draw from the current belief."""
        m, S = self.belief(); x = self.rng.multivariate_normal(m, S, method="cholesky")[:-1]; return self.grid[int(np.where(self.ok, x, -np.inf).argmax())]
    def reward(self, k, p_beta): return -.7 * (p_beta * self.scale - PB0) / (PB1 - PB0) + self.cost[k]
    def add(self, freq, amp, p_beta):
        if not (np.isfinite(p_beta) and p_beta > 0): raise ValueError(f"p_beta must be a positive number, got {p_beta}")
        k = self.index(freq, amp); w = self.reward(k, p_beta); u = np.zeros(len(self.grid) + 1); u[[k, -1]] = 1; self.P += np.outer(u, u) / self.noise**2; self.r += u * w / self.noise**2; self.log.append((k, w))
    def best(self, draws=4000):
        """Best allowed setting so far, its expected reward gain over no DBS (with SD), the chance that it is the best allowed one, and the runners-up."""
        m, S = self.belief(); o = np.argsort(-np.where(self.ok, m[:-1], -np.inf))[:self.ok.sum()]; z = self.index(0, 0); X = np.random.default_rng(0).multivariate_normal(m, S, draws, method="cholesky")[:, :-1]; w = np.where(self.ok, X, -np.inf).argmax(1)
        T = [dict(freq=self.grid[k][0], amp=self.grid[k][1], gain=float(m[k] - m[z]), sd=float(np.sqrt(max(S[k, k] + S[z, z] - 2 * S[k, z], 0))), p_best=float(np.mean(w == k)), trials=sum(i == k for i, _ in self.log)) for k in o]; return dict(T[0], others=T[1:])
    def repeat_sd(self):
        """SD between repeats of the same setting, or None with fewer than 10 spare repeats."""
        g = {}; [g.setdefault(k, []).append(w) for k, w in self.log]; n = sum(len(v) - 1 for v in g.values()); return float(np.sqrt(sum(np.var(v) * len(v) for v in g.values()) / n)) if n >= 10 else None

def reader(session, mode):
    """p_beta of consecutive 1 s trials on a running twin, read as the controller reads it (first 0.95 s)."""
    f = np.fft.fftfreq(950, 1e-3); b = (f >= 13) & (f <= 35)
    return lambda freq, amp: float(np.abs(np.fft.fft(session.step(1000, mode, float(freq), float(amp))["vgi"][:950].astype(float)))[b].sum() * 100)
