"""Python interface to the compiled BGT model, including the `pd` and `med` variables."""
import ctypes as C, os, subprocess
from pathlib import Path
import numpy as np
_d = Path(__file__).parent
_so = _d / "_bgt.so"
if not _so.exists() or _so.stat().st_mtime < (_d / "bgt.c").stat().st_mtime:
    tmp = _d / f"_bgt.{os.getpid()}.so"
    subprocess.check_call(["gcc", "-O3", "-march=native", "-fopenmp-simd", "-fno-math-errno", "-fno-trapping-math", "-ffp-contract=fast", "-mprefer-vector-width=512", "-shared", "-fPIC", str(_d / "bgt.c"), "-o", str(tmp), "-lm"])
    os.replace(tmp, _so)
_lib = C.CDLL(str(_so))
FIELDS = ["I_stn", "I_gpe", "I_gpi", "g_gesn", "g_snge", "g_gege", "g_sngi", "g_gegi", "g_gith",
          "gahp_stn", "gt_stn", "gca_stn", "noise_sd", "noise_tau", "shared"]
class _P(C.Structure):
    _fields_ = [(f, C.c_double) for f in FIELDS]
DT = 0.01  # ms

def base_params(pd=1.0):
    """Parameter values hard-coded in bgn_init.m / bgn_step.m, for a given `pd`."""
    return dict(I_stn=33 - 10 * pd, I_gpe=21 - 13 * pd, I_gpi=22 - 6 * pd, g_gesn=1.0, g_snge=0.3, g_gege=1.0,
                g_sngi=0.3, g_gegi=1.0, g_gith=0.08, gahp_stn=20.0, gt_stn=0.5, gca_stn=2.0,
                noise_sd=0.0, noise_tau=5.0, shared=0.5)

def dbs_train(T, freq, amp, width_ms=0.3, biphasic=True):
    """Same pulse train as bgn_step.m: biphasic, 0.15 ms per phase, uA/cm^2."""
    x = np.zeros(T)
    if amp == 0 or freq == 0: return x
    n = round(width_ms / DT); p = np.full(n, float(amp))
    if biphasic: p[round(n / 2):] = -amp
    for j in range(0, T, round(1000 / freq / DT)):
        x[j:j + n] = p[:T - j]
    return x

def smc_train(T, rng, f=14.0, cv=0.2):
    x = np.zeros(T); A = 1 / cv**2; i = round(1000 / rng.gamma(A, f / A) / DT)
    while i + 500 < T:
        x[i:i + 500] = 3.5; i += round(1000 / rng.gamma(A, f / A) / DT)
    return x

def run(params, tmax=1000.0, seed=0, dbs=None, freq=0, amp=0, dec=100, v0=None, r=None, Istim=None, full=False, stim_gain=None):
    """Simulate tmax ms.  Returns dict: population means block-averaged to 100/dec kHz, firing rates in Hz."""
    T = int(round(tmax / DT)) + 1; rng = np.random.default_rng(seed)
    if v0 is None: v0 = -62 + 5 * rng.standard_normal(40)
    if r is None: r = 2 * rng.standard_normal(10)
    if Istim is None: Istim = smc_train(T, rng)
    if dbs is None: dbs = dbs_train(T, freq, amp)
    a = [np.ascontiguousarray(z, dtype=float) for z in (v0, r, Istim, dbs)]
    if len(a[3]) < T: a[3] = np.pad(a[3], (0, T - len(a[3])))
    M = (T + dec - 1) // dec; o = np.empty((4, M), np.float32); spk = np.empty(4, np.float32)
    V = np.empty((T, 40)) if full else None
    dp = C.POINTER(C.c_double); fp = C.POINTER(C.c_float); pt = lambda z: z.ctypes.data_as(dp)
    p = {**base_params(), **params}; sg = np.ascontiguousarray(np.ones(10) if stim_gain is None else stim_gain, dtype=float)
    bad = _lib.bgt_run(C.byref(_P(*[p[f] for f in FIELDS])), T, C.c_double(DT), *[pt(z) for z in a], C.c_uint64(seed + 1), dec,
                       *[o[k].ctypes.data_as(fp) for k in range(4)], spk.ctypes.data_as(fp), pt(V) if full else None, None, pt(sg), None)
    return dict(ok=not bad, fs=1e5 / dec, vgi=o[0], vsn=o[1], vge=o[2], isyn=o[3], rate=spk / 10 / tmax * 1000, V=V)

def p_beta(sig, fs=1e5, band=(13, 35)):
    """calculate_pb_new() of the BGT repository: sum of |FFT| over the band (positive freqs)."""
    f = np.fft.rfftfreq(len(sig), 1 / fs); k = (f >= band[0]) & (f <= band[1])
    return float(np.abs(np.fft.rfft(sig))[k].sum())

NSTATE = 5 + 27 * 10
def stim_gains(coverage=1.0, spread=0.0, seed=0):
    """Per-cell DBS strength: `coverage` = fraction of STN cells reached (fractional cells get a partial field),
    `spread` = SD of log-gain among them.  Cell order is random but fixed by `seed` (electrode position)."""
    from scipy.stats import norm
    g = np.clip(coverage * 10 - np.arange(10), 0, 1) * np.exp(spread * norm.ppf((np.arange(10) + .5) / 10)[::-1])
    return g[np.random.default_rng(1234 + seed).permutation(10)]

class Stepper:
    """Resumable simulation: advance in chunks, changing parameters and stimulation between chunks."""
    def __init__(self, seed=0, dec=100, stim_gain=None, r=None):
        self.sg = np.ascontiguousarray(np.ones(10) if stim_gain is None else stim_gain, dtype=float)
        rng = np.random.default_rng(seed); self.v0 = -62 + 5 * rng.standard_normal(40); self.r = 2 * rng.standard_normal(10) if r is None else np.asarray(r, float)
        self.seed, self.dec, self.rng, self.state, self.t = seed, dec, rng, np.zeros(NSTATE), 0
        self._ist = np.zeros(0); self.phase = 0          # steps until the next DBS pulse
    def step(self, params, ms, freq=0, amp=0, width_ms=0.3, dbs=None, cx=None):
        """Advance `ms`; returns mean GPi, STN, GPe voltage at 100/dec kHz and spike counts per nucleus.
        The pulse train stays periodic across chunks when freq is unchanged. dbs: custom waveform instead.
        cx: extra current common to all STN cells, one value per DT."""
        n = int(round(ms / DT)); M = (n + self.dec - 1) // self.dec
        while len(self._ist) < n + 1: self._ist = np.concatenate([self._ist, smc_train(int(2e5), self.rng)])
        if dbs is None:
            dbs = getattr(self, "_tail", np.zeros(0))[:n]; dbs = np.pad(dbs, (0, n - len(dbs)))
            if amp and freq:
                w = round(width_ms / DT); p = np.full(w, float(amp)); p[round(w / 2):] = -amp; per = round(1000 / freq / DT)
                self.phase = min(self.phase, per); b = np.pad(dbs, (0, w)); j = self.phase
                while j < n: b[j:j + w] = p; j += per
                self.phase = j - n; dbs, self._tail = b[:n], b[n:]
            else: self.phase = max(0, self.phase - n); self._tail = np.zeros(0)
        o = np.empty((4, M), np.float32); spk = np.empty(4, np.float32); dp, fp = C.POINTER(C.c_double), C.POINTER(C.c_float)
        q = {**base_params(), **params}; a = [np.ascontiguousarray(z, float) for z in (self.v0, self.r, self._ist[:n + 1], dbs)]; self._ist = self._ist[n:]
        bad = _lib.bgt_run(C.byref(_P(*[q[f] for f in FIELDS])), n, C.c_double(DT), *[z.ctypes.data_as(dp) for z in a], C.c_uint64(self.seed + 1), self.dec,
                           *[o[k].ctypes.data_as(fp) for k in range(4)], spk.ctypes.data_as(fp), None, self.state.ctypes.data_as(dp), self.sg.ctypes.data_as(dp), None if cx is None else np.ascontiguousarray(cx, float).ctypes.data_as(dp))
        if bad: raise FloatingPointError("simulation diverged")
        self.t += ms; self.last_dbs = a[3]
        return dict(vgi=o[0], vsn=o[1], vge=o[2], spikes=spk)
