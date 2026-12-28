"""Beta bursts: how they are measured, and the rhythmic input that makes them in a twin.

Measured as usual in patients: envelope of the band peak +-3 Hz (smoothed over 0.1 s), a burst is a stretch of at least 0.1 s above the 75th percentile of the
same recording, a LONG burst lasts at least 0.5 s.  Patient signals have their 1/f background removed first, as for the spectra the twins are fitted to.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert
LAGS = (150, 300, 500)                                             # ms, envelope autocorrelation

def whiten(x, exponent):
    F = np.fft.rfft(x); return np.fft.irfft(F * np.maximum(np.fft.rfftfreq(len(x), 1e-3), 1)**(exponent / 2), len(x))
def peak(S, freq):
    """Beta peak (Hz) of a mean |FFT| spectrum without 1/f background, kept 3 Hz away from the edges of 13-35 Hz."""
    S = np.convolve(np.pad(np.asarray(S)[:70], 2, "edge"), np.array([1, 2, 3, 2, 1]) / 9, "valid"); k = (freq[:70] >= 14) & (freq[:70] <= 34); return float(freq[:70][k][S[k].argmax()])
def envelope(x, hz): return np.convolve(np.abs(hilbert(sosfiltfilt(butter(4, [max(10, hz - 3), hz + 3], "band", fs=1000, output="sos"), x))), np.ones(100) / 100, "same")
def durations(e, ok, q=75):
    a = e > np.percentile(e[ok], q); d = np.diff(np.r_[0, a.astype(int), 0]); s, t = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return np.array([v - u for u, v in zip(s, t) if ok[u:v].all() and v - u >= 100])
def stats(x, hz, ok=None):
    """x: 1 kHz.  rate = bursts/min, long = long bursts/min, dur = mean duration (ms), cv = SD/mean of the envelope, ac = its autocorrelation at LAGS."""
    x = np.asarray(x, float); ok = np.ones(len(x), bool) if ok is None else ok.copy(); ok[:300] = ok[-300:] = False
    e = envelope(x - x.mean(), hz); L = durations(e, ok); m = ok.sum() / 60000; z = (e - e[ok].mean()) / e[ok].std(); ac = []
    for l in LAGS: k = ok[l:] & ok[:-l]; ac.append(float((z[l:][k] * z[:-l][k]).mean()))
    return dict(rate=len(L) / m, long=(L >= 500).sum() / m, dur=float(L.mean()), cv=float(e[ok].std() / e[ok].mean()), ac=ac, minutes=m)

SE = dict(long=.20, dur=.035, cv=.045, ac=.05)                     # sampling error of 2.5 min, from the two halves of 20 recordings: sqrt(long), log dur, log cv, ac
def misfit(a, t):
    return float(((np.sqrt(a["long"]) - np.sqrt(t["long"])) / SE["long"])**2 + (np.log(a["dur"] / t["dur"]) / SE["dur"])**2 + (np.log(a["cv"] / t["cv"]) / SE["cv"])**2 + (((np.array(a["ac"]) - t["ac"]) / SE["ac"])**2).sum())

class Train:
    """Rhythmic STN current in bursts: duration gamma (shape 4, mean `dur` s), silent gap exponential (mean `gap` s), frequency `hz`, amplitude `amp` (uA/cm2),
    random phase, 50 ms on- and offset.  Runs on through chunks and mode changes."""
    RAMP = 5000
    def __init__(self, seed): self.rng = np.random.default_rng(seed); self.wait = None; self.i = self.n = 0; self.ph = 0.
    def step(self, b, n):
        """n samples of 0.01 ms."""
        out = np.zeros(n); j = 0
        if self.wait is None: self.wait = int(self.rng.exponential(b["gap"]) * 1e5)
        while j < n:
            if self.wait: k = min(self.wait, n - j); self.wait -= k; j += k; continue
            if not self.n: self.n, self.i, self.ph = max(int(self.rng.gamma(4, b["dur"] / 4) * 1e5), 2), 0, self.rng.uniform(0, 2 * np.pi)
            k = min(self.n - self.i, n - j); q = np.arange(self.i, self.i + k); out[j:j + k] = b["amp"] * np.minimum(1, np.minimum(q, self.n - q) / self.RAMP) * np.sin(2 * np.pi * b["hz"] * 1e-5 * q + self.ph); self.i += k; j += k
            if self.i == self.n: self.n = 0; self.wait = int(self.rng.exponential(b["gap"]) * 1e5)
        return out
