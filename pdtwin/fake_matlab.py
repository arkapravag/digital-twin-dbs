"""Stand-in for the MATLAB engine: code written for bgn_init.m / bgn_step.m talks to a twin instead, unmodified.

    import pdtwin.fake_matlab as fm; fm.install(twin_dict, mode="off_rest", seed=1)     # BEFORE importing the controller
After that `matlab.engine.start_matlab()` returns an engine whose bgn_step(freq, amp, n) advances ONE continuous brain and writes
bgn_vars.mat (vgi: 10 x n at 0.01 ms, dbs: 1 x n) into the current directory.  bgn_init does not reset the brain: a patient is not
rebooted between settings.  Use restart=True for the original behaviour (new random initial state each time)."""
import sys, types
import numpy as np, scipy.io
from .brain import Brain
class Engine:
    def __init__(self, twin, mode=None, seed=0, restart=False): self.b, self.mode, self.seed, self.restart = Brain(twin), mode, seed, restart; self.s = self.b.session(seed); self.s.step(2000, mode); self.log = []
    def cd(self, *a, **k): pass
    def quit(self): pass
    def bgn_init(self, pd, tmax, seed, nargout=0):
        if self.restart: self.s = self.b.session(int(seed))
    def bgn_step(self, freq, amp, n, nargout=2):
        ms = int(round(n / 100)); D = []; st = self.s.sim.step
        def step(*a, **k): o = st(*a, **k); D.append(self.s.sim.last_dbs.copy()); return o
        self.s.sim.step = step
        try: o = self.s.step(ms, self.mode, float(freq), float(amp))
        finally: self.s.sim.step = st
        v = np.repeat(o["vgi"], 100); scipy.io.savemat("bgn_vars.mat", dict(vgi=np.broadcast_to(v, (10, len(v))), dbs=np.concatenate(D)[None])); self.log.append((float(freq), float(amp), o["p_beta"])); return None, None
def install(twin, **kw):
    e = Engine(twin, **kw); m, s = types.ModuleType("matlab"), types.ModuleType("matlab.engine"); s.start_matlab = lambda *a, **k: e; m.engine = s; sys.modules["matlab"], sys.modules["matlab.engine"] = m, s; return e
