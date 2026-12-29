"""Digital twin of one patient: ONE brain (circuit + wiring + electrode), many modes, drift over time, DBS.

    b = Brain.load("patient.json"); s = b.session(seed=1)
    s.step(1000, mode="off_rest")                                    # 1 s of rest, OFF medication
    s.step(1000, mode="off_rest", freq=130, amp=1000)                # DBS on, same brain
    s.step(1000, mode={"on_rest": .5})                               # half-way to the ON state
    s.step(1000, mode={"on_rest": 1, "off_move": 1})                 # shifts add: moving, ON medication
A mode is a small shift of the circuit parameters away from the reference mode; wiring and electrode never change.
"""
import json, pickle
from pathlib import Path
import numpy as np
from .model import Stepper, run, stim_gains
from .twin import NAMES, to_params, summarize, loss_terms, smooth, K_HEALTHY
from .patient import NW, BETA, FREQ
from . import bursts as BU
SPREAD = .7; DBS_FREQ, DBS_AMP, POP_RATIO = 130, 1000, .88        # clinical DBS in model units; population p_beta(DBS)/p_beta(none)
JITTER_RHO = .05                                                   # fast state: correlation over 0.95 s
K_SITE = dict(vgi=K_HEALTHY, vsn=266600.)                          # p_beta of the unmodified model at pd = 0, read in GPi / in STN
CHUNK = 250                                                        # ms between updates of the slow state

# ------------------------------------------------------------------ how DBS settings other than the clinical one act (scripts/46)
RESPONSE = dict(scale=.6, drive=1.14, width=.32)                    # shared by all patients, fitted to published recordings (scripts/46)
def drive_gain(resp, freq, amp):
    """Factor on the input that reaches the STN (noise and bursts) during DBS: 1 + drive at 60 Hz and full amplitude, fading on both sides of 60 Hz."""
    if not resp or not freq or not amp: return 1.
    return 1 + resp["drive"] * np.exp(-.5 * (np.log(freq / 60) / resp["width"])**2) * (1 - np.exp(-(amp / 500)**2))

# ------------------------------------------------------------------ what is left of the DBS effect after DBS stops (scripts/63)
AFTER = dict(tau=5., on=.3)                                         # seconds; patients' beta is back about 9 s after the end of DBS, the bare circuit's within 0.5 s
SHARE_F, SHARE_A = (55, 90, 130, 180), (0, 250, 500, 1000, 2000, 3500, 5000)
SHARE = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.14, 0.24, 0.3, 0.54, 0.68, 0.77], [0.0, 0.28, 0.77, 1.0, 1.22, 1.35, 1.36], [0.0, 0.27, 0.88, 1.23, 1.53, 1.68, 1.83]])
def dbs_depth(freq, amp):
    """Suppression at a setting as a share of that at 130 Hz / 1000 uA/cm2: mean of 80 twins of 10 patients; 0 where DBS does not lower beta."""
    if not freq or not amp: return 0.
    return float(np.interp(amp, SHARE_A, [np.interp(np.log(freq), np.log(SHARE_F), q) for q in SHARE.T]))

# ------------------------------------------------------------------ targets
def dynamics(pbw):
    """Split window-to-window variance of log p_beta into a slow AR(1) state (sd, rho per 0.95 s) and fast noise."""
    p = np.log(np.asarray(pbw)[::2]); p = p - p.mean(); v = p.var()
    if len(p) < 30: return dict(sd=0., rho=.5, fast=float(np.sqrt(v)))
    c1, c2 = (p[1:] * p[:-1]).mean(), (p[2:] * p[:-2]).mean()
    if c1 <= 0: return dict(sd=0., rho=.5, fast=float(np.sqrt(v)))
    rho = float(np.clip(c2 / c1, .3, .95)); s2 = min(c1 / rho, .8 * v); return dict(sd=float(np.sqrt(s2)), rho=rho, fast=float(np.sqrt(v - s2)))
def make_target(A, ap_off, ap_exp, site="vgi"):
    """|FFT| windows of the patient -> spectrum in model units, whitened by the reference 1/f background."""
    A = np.asarray(A) / background(ap_off, ap_exp) * K_SITE[site] / BETA.sum(); pb = A[:, BETA].sum(1); d = dynamics(pb)
    return dict(S=A.mean(0), pb=float(pb.mean()), cv=max(d["fast"], .06), pbw=pb, dyn=d)
def background(off, ex): return np.sqrt(np.pi / 4 * 10**off * np.maximum(FREQ, 1)**(-ex) * 1000 * NW / 2) * 100

# ------------------------------------------------------------------ fitting
def _sim(a):
    u, r, g, seed, T, freq, amp, *site = a; o = run(to_params(u), tmax=T, seed=seed, r=r, freq=freq, amp=amp, stim_gain=g)
    if not o["ok"]: return None
    z = summarize(o, *site); return z["S"][:70], z["pb"], z["cv"], o["rate"]
def _at(site, pmap): return lambda f, J: pmap(f, [(*j, site) for j in J])          # the same _sim jobs, read at `site`
def _avg(R):
    if any(x is None for x in R): return None
    return [np.mean([x[j] for x in R], 0) for j in range(4)]
COV = np.array([.1, .2, .35, .5, .7, 1.]); XG = np.array([-.6, -.35, -.15, 0, .15, .35, .6])

def fit_brain(targets, em, pmap, dbs=(), rounds=3, wiring_seed=0, seed=0, log=lambda *a: None, site="vgi"):
    """targets: {mode: target}, first = reference.  dbs: [dict(mode, ratio, freq, amp)] measured p_beta(DBS)/p_beta(no DBS).
    pmap: parallel map.  site: model signal that is matched to the recording ("vgi" GPi voltage, "vsn" STN voltage); em must belong to it.
    Returns the twin as a JSON-ready dict."""
    pmap = _at(site, pmap)
    from . import modefit as M
    names = list(targets); n = len(names); assert n <= M.MAXM, f"at most {M.MAXM} modes"
    T = np.zeros((M.MAXM, M.NB + 1)); w = np.zeros(M.MAXM); w[:n] = 1
    for i, k in enumerate(names): T[i] = np.r_[np.log(smooth(targets[k]["S"])), targets[k]["cv"]]
    T[n:] = T[0]; rng = np.random.default_rng(seed); r = 2 * np.random.default_rng(1000 + wiring_seed).standard_normal(10); C = []
    def score(cs, ns, s0):
        R = pmap(_sim, [(c["um"][i], r, None, s0 + s, 5500., 0, 0) for c in cs for i in range(n) for s in range(ns)])
        for j, c in enumerate(cs):
            Z = [_avg(R[(j * n + i) * ns:(j * n + i + 1) * ns]) for i in range(n)]
            if any(z is None for z in Z): c["L"] = 1e9; continue
            c["pb"] = np.array([z[1] for z in Z]); d = c["um"] - c["um"][0]
            c["L"] = float(sum(loss_terms(dict(S=z[0], pb=z[1], cv=z[2]), z[3], targets[k]).sum() for z, k in zip(Z, names)) + .2 * (d**2).sum() / .01)
        return sorted(cs, key=lambda c: c["L"])
    for rd in range(rounds):
        st = rng.uniform(.05, .95, (24, M.D))
        if C: st[:8] = np.clip(np.array([c["um"][0] for c in C[:4] for _ in range(2)]) + rng.normal(0, .05, (8, M.D)), .01, .99)
        u, d, _ = M.propose_j(em, T, w, st, lam=.2, seed=seed * 10 + rd); u, d = np.array(u, float), np.array(d, float); new = []
        for k in range(len(u)):
            if len(new) < 6 and all(np.abs(u[k] - c["um"][0]).max() > .08 for c in new): new.append(dict(um=np.clip(u[k] + d[k, :n], 0, 1)))
        C = sorted(C + score(new, 2, 100 * rd + 1), key=lambda c: c["L"]); log(f"  round {rd}: best loss {C[0]['L'] / n:.1f} per mode")
    C = [c for c in C if c["L"] < 1e8]
    if not C: raise RuntimeError("no stable circuit found")
    C = score(C[:8], 4, 901)
    # ---- electrode: how many STN cells DBS reaches; measured DBS also selects among circuits that fit equally well
    meas = [{**dict(freq=DBS_FREQ, amp=DBS_AMP, sig=.05), **x} for x in dbs] or [dict(mode=names[0], ratio=POP_RATIO, freq=DBS_FREQ, amp=DBS_AMP, sig=.15)]
    G = [stim_gains(c, SPREAD, 0) for c in COV]; ns = 4
    J = [(c["um"][names.index(x["mode"])], r, g, 901 + s, 5500., x["freq"], x["amp"]) for c in C for x in meas for g in G for s in range(ns)]
    R = np.array([np.nan if z is None else z[1] for z in pmap(_sim, J)]).reshape(len(C), len(meas), len(COV), ns).mean(-1); xs = np.linspace(0, 1, 101)
    for j, c in enumerate(C):
        E = 0
        for q, x in enumerate(meas): E = E + ((np.interp(xs, np.r_[0, COV], np.r_[0, np.log(R[j, q] / c["pb"][names.index(x["mode"])])]) - np.log(x["ratio"])) / x["sig"])**2
        E = np.nan_to_num(E, nan=1e9); k = int(np.argmin(E)); c["cov"], c["Ld"] = float(xs[k]), float(E[k])
    b = min(C, key=lambda c: c["L"] + 2 * c["Ld"]); log(f"  circuit chosen: loss {b['L'] / n:.1f} per mode, DBS misfit {b['Ld']:.2f}, coverage {b['cov']:.2f}")
    # ---- beta axis of every mode: trims p_beta exactly and carries the slow dynamics
    ax = [np.array(M.axis(em, M.jnp.array(b["um"][i], M.jnp.float32)), float) for i in range(n)]
    ax = [a * min(1, .5 / max(np.abs(a).max() * .6, 1e-9)) for a in ax]
    R = np.array([np.nan if z is None else z[1] for z in pmap(_sim, [(np.clip(b["um"][i] + x * ax[i], 0, 1), r, None, 2000 + s, 5500., 0, 0) for i in range(n) for x in XG for s in range(5)])]).reshape(n, len(XG), 5).mean(-1)
    X = np.linspace(-.6, .6, 61); md = {}
    for i, k in enumerate(names):
        ok = np.isfinite(R[i]); y = np.maximum.accumulate(np.polyval(np.polyfit(XG[ok], np.log(R[i][ok]), 3), X)); y = y + 1e-6 * np.arange(61)
        x0 = float(np.interp(np.log(targets[k]["pb"]), y, X)); t = targets[k]
        md[k] = dict(u=np.clip(b["um"][i] + x0 * ax[i], 0, 1), axis=ax[i].tolist(), curve_x=(X - x0).round(4).tolist(), curve_logpb=y.round(5).tolist(), dyn=t.get("dyn", dict(sd=0., rho=.5)), p_beta=t["pb"])
    u0 = md[names[0]]["u"]
    for k in names: md[k]["shift"] = (md[k].pop("u") - u0).tolist()
    return dict(version=2, reference=names[0], u=u0.tolist(), param_names=NAMES, wiring=r.tolist(), modes=md, loss_per_mode=b["L"] / n,
                electrode=dict(coverage=b["cov"], spread=SPREAD, position=0, source="patient DBS recording" if dbs else "population median (no DBS recording given)"), k_healthy=K_SITE[site], site=site)

# ------------------------------------------------------------------ electrode refinement (needs only the twin, so it can also be run on a saved one)
def change(S1, S0): return np.log(smooth(np.asarray(S1)[:70]) / smooth(np.asarray(S0)[:70]))
def fit_electrode(d, dbs, pmap, positions=8, keep=6, seed0=7000):
    """Which STN cells DBS reaches (position) and how many (coverage), from the measured change of the whole beta spectrum.
    dbs: [dict(mode, ratio, freq, amp, S, S0)], S/S0 = patient's mean spectra with/without DBS in that mode."""
    dbs = [{**dict(freq=DBS_FREQ, amp=DBS_AMP), **x} for x in dbs]; d = json.loads(json.dumps(d)); r = np.array(d["wiring"]); us = [np.array(d["u"]) + d["modes"][x["mode"]]["shift"] for x in dbs]
    pmap = _at(d.get("site", "vgi"), pmap)
    def score(E, seeds):
        base = pmap(_sim, [(u, r, None, s, 5500., 0, 0) for u in us for s in seeds]); R = pmap(_sim, [(u, r, stim_gains(c, SPREAD, p), s, 5500., x["freq"], x["amp"]) for p, c in E for u, x in zip(us, dbs) for s in seeds]); n = len(seeds); L = []
        for i in range(len(E)):
            l = 0
            for q, x in enumerate(dbs):
                a, b = _avg(R[(i * len(dbs) + q) * n:][:n]), _avg(base[q * n:][:n])
                if a is None or b is None: l = 1e9; break
                e = change(a[0], b[0]) - change(x["S"], x["S0"]); l += (np.log(a[1] / b[1] / x["ratio"]) / .05)**2 + np.mean((e - e.mean())**2) / .15**2
            L.append(l)
        return np.array(L)
    E = [(p, c) for p in range(positions) for c in (.1, .2, .3, .45, .6, .8, 1.)]; L = score(E, range(seed0, seed0 + 3)); F = []
    for i in np.argsort(L)[:keep]: p, c = E[i]; F += [(p, round(max(.03, c + h), 3)) for h in (-.06, 0, .06) if c + h <= 1]
    L = score(F, range(seed0 + 50, seed0 + 58)); p, c = F[int(np.argmin(L))]
    d["electrode"].update(position=int(p), coverage=float(c), misfit=float(L.min()), source="patient DBS recording"); return d

# ------------------------------------------------------------------ fluctuations (needs only the twin and the patient's p_beta windows)
def autocov(series, piece=40):
    """Autocovariance (lag 0, 1) of log p_beta in consecutive 1-s windows, within pieces of `piece` windows."""
    X = [np.log(x[i:i + piece]) for x in series for i in range(0, max(1, len(x) - piece + 1), piece)]; X = [x - x.mean() for x in X]
    return [float(np.mean([(x[k:] * x[:len(x) - k]).mean() for x in X])) for k in (0, 1)]
def _steady(a): d, mode, seed = a; return Brain(d).simulate([(42, mode)], seed=seed, drift=False)["p_beta_lfp"][2:]
SLOW_RHO, SLOW_LAGS = .7, 9                                       # memory of the slow swings per 0.95 s, shared by all patients, and lags used (scripts/59)
def autocov_lags(series, piece=40, lags=SLOW_LAGS):
    X = [np.log(np.asarray(x[i:i + piece], float)) for x in series for i in range(0, max(1, len(x) - piece + 1), piece)]; X = [x - x.mean() for x in X]
    return np.mean([[(x[k:] * x[:len(x) - k]).mean() for k in range(lags)] for x in X], 0)
def slow_shape(rho=SLOW_RHO, piece=40, lags=SLOW_LAGS):
    """Autocovariance that a slow state of variance 1 shows in pieces of this length whose own mean has been removed."""
    H = np.eye(piece) - 1 / piece; M = H @ rho**np.abs(np.subtract.outer(np.arange(piece), np.arange(piece))) @ H; return np.array([np.diag(M, k).mean() for k in range(lags)])
def fit_fluctuations(d, targets, pmap, seeds=4, seed0=500, own=None):
    """Set the slow and fast (`jitter`) beta fluctuation of every mode so that, on top of what the circuit and its bursts do by themselves, 1-s p_beta varies as
    in the patient, over 8 s.  One recording is too short to tell how long its swings last, so that memory is shared (SLOW_RHO) and only the two strengths are
    fitted.  Gains are properties of the model, measured by putting known fluctuations into 20 twins (scripts/38 gain): slow variance s2 shows up as .72 s2, fast
    variance j2 as .6 j2 at lag 0 and .08 j2 at lag 1.  Both raise mean p_beta by about the variance on top of the usual variance/2; `bias` takes that out again.
    own: {mode: autocov_lags without slow and fast state}, if already known."""
    from scipy.optimize import nnls
    d = json.loads(json.dumps(d)); M = [m for m in d["modes"] if m in targets and len(targets[m].get("pbw", ())) >= 60]
    if own is None: R = pmap(_steady, [(d, m, seed0 + s) for m in M for s in range(seeds)]); own = {m: autocov_lags(R[i * seeds:(i + 1) * seeds]) for i, m in enumerate(M)}
    F = np.zeros(SLOW_LAGS); F[:2] = .6, .08
    for m in M:
        x = np.asarray(targets[m]["pbw"])[::2]; e = autocov_lags([x]) - own[m]; (s2, j2), _ = nnls(np.c_[.72 * slow_shape(piece=min(40, len(x))), F], e)
        d["modes"][m]["dyn"].update(sd=float(min(s2**.5, .45)), rho=SLOW_RHO, jitter=float(min(j2**.5, .45)), bias=1.5)
    return d

# ------------------------------------------------------------------ bursts (needs the twin and, per mode, the patient's burst statistics)
def _burst(a):
    d, mode, seed, T, hz = a; o = Brain(d).simulate([(T, mode)], seed=seed); v = o["vgi" if d.get("site", "vgi") == "vgi" else "vsn"].astype(float); return BU.stats(v, hz), float(np.log(o["p_beta_lfp"].mean()))
def fit_bursts(d, targets, pmap, seconds=150, keep=4, seed0=900):
    """Add a rhythmic STN input in bursts at the patient's beta peak, so that beta bursts are as long, frequent and variable as in the patient.
    targets: {mode: bursts.stats(...) of the patient + hz}.  Mean p_beta is kept (x0).  Run fit_fluctuations afterwards: it adds what is still missing in 1-s p_beta."""
    d = json.loads(json.dumps(d))
    for m, t in targets.items():
        M = d["modes"][m]; M["dyn"]["jitter"] = 0.; x, y = np.array(M["curve_x"]), np.array(M["curve_logpb"]); want = np.log(M["p_beta"])
        def tw(a, L, g, x0): e = {**d, "modes": {**d["modes"], m: {**M, "burst": dict(hz=t["hz"], amp=a, dur=L, gap=g, x0=x0)}}}; return e
        def go(C, seeds, T): R = pmap(_burst, [(tw(*c), m, s, T, t["hz"]) for c in C for s in seeds]); n = len(seeds); return [({k: np.mean([r[0][k] for r in R[i * n:][:n]], 0) for k in R[0][0]}, np.mean([r[1] for r in R[i * n:][:n]])) for i in range(len(C))]
        move = lambda x0, l: float(np.clip(x0 + .8 * (np.interp(want, y, x) - np.interp(l, y, x)), -.4, .4))
        C = [(0., .5, 2., 0.)] + [(a, L, g, 0.) for a in (3., 6., 9., 13.) for L, g in ((.35, .8), (.35, 2.5), (.7, 1.5), (.7, 5.), (1.2, 3.))]; R = go(C, [seed0], 100); i = np.argsort([BU.misfit(r[0], t) for r in R])[:keep]
        C = [(*C[j][:3], move(0., R[j][1])) for j in i]; C += [(a * f, L, g, x0) for a, L, g, x0 in C[:1] for f in (.8, 1.25) if a]; R = go(C, [seed0 + 1, seed0 + 2, seed0 + 3], seconds); j = int(np.argmin([BU.misfit(r[0], t) for r in R])); a, L, g, x0 = C[j]
        if a: M["burst"] = dict(hz=float(t["hz"]), amp=a, dur=L, gap=g, x0=move(x0, R[j][1]), misfit=float(BU.misfit(R[j][0], t)))
    return d
def copy_bursts(d, pairs, pmap, seconds=60, seeds=4, hz={}):
    """Give modes without a continuous recording the bursts of another one, {to: from}, at their own peak if in `hz`; mean p_beta is kept."""
    d = json.loads(json.dumps(d)); P = {b: a for b, a in pairs.items() if "burst" in d["modes"][a]}
    for b, a in P.items(): d["modes"][b]["burst"] = dict(d["modes"][a]["burst"], hz=float(hz.get(b, d["modes"][a]["burst"]["hz"]))); d["modes"][b]["dyn"]["jitter"] = 0.
    R = pmap(_burst, [(d, m, 950 + s, seconds, d["modes"][m]["burst"]["hz"]) for m in P for s in range(seeds)])
    for i, m in enumerate(P): M = d["modes"][m]; l = np.mean([r[1] for r in R[i * seeds:][:seeds]]); f = lambda q: np.interp(q, M["curve_logpb"], M["curve_x"]); B = M["burst"]; B["x0"] = float(np.clip(B["x0"] + .8 * (f(np.log(M["p_beta"])) - f(l)), -.4, .4))
    return d
def _mean(a): d, mode, f, amp, seed, T = a; return float(np.log(Brain(d).simulate([(2, mode, f, amp), (T, mode, f, amp)], seed=seed, drift=False)["p_beta_lfp"][2:].mean()))
def fit_coverage(d, dbs, pmap, seeds=8, seconds=20, seed0=970):
    """How many STN cells DBS must reach so that p_beta(DBS)/p_beta(none) is right with everything else the twin now contains (bursts change it a little).
    dbs: [dict(mode, ratio, freq, amp)].  The electrode position stays."""
    d = json.loads(json.dumps(d)); c0 = d["electrode"]["coverage"]; C = np.unique(np.clip(c0 * np.array([.4, .6, .8, 1., 1.25, 1.6]), .03, 1).round(3)); at = lambda c: {**d, "electrode": {**d["electrode"], "coverage": float(c)}}; dbs = [{**dict(freq=DBS_FREQ, amp=DBS_AMP), **x} for x in dbs]
    R = np.array(pmap(_mean, [(at(C[0] if k is None else k), x["mode"], *((0, 0) if k is None else (x["freq"], x["amp"])), seed0 + s, seconds) for x in dbs for k in (None, *C) for s in range(seeds)])).reshape(len(dbs), len(C) + 1, seeds).mean(-1); e = R[:, 1:] - R[:, :1]; want = np.log([x["ratio"] for x in dbs])
    F = np.linspace(C[0], C[-1], 200); L = sum((np.polyval(np.polyfit(np.log(C), y, min(2, len(C) - 1)), np.log(F)) - w)**2 for y, w in zip(e, want)) + 1e-4 * np.log(F / c0)**2
    d["electrode"].update(coverage=float(F[L.argmin()].round(3)), coverage_without_bursts=c0); return d

def fit_response(d, dbs, pmap, response=RESPONSE):
    """Give the twin the response to DBS settings seen in published recordings, then the coverage that restores the patient's own DBS effect.
    dbs: [dict(mode, ratio, freq, amp)]; empty = population effect."""
    d = json.loads(json.dumps(d)); e = d["electrode"]; e.pop("after", None); e.update(response=dict(response), coverage=float(np.clip(e["coverage"] * 1.5, .03, 1))); dbs = [{k: x[k] for k in ("mode", "ratio", "freq", "amp") if k in x} for x in dbs] or [dict(mode=d["reference"], ratio=POP_RATIO)]
    for _ in range(2): d = fit_coverage(d, dbs, pmap); d["electrode"].pop("coverage_without_bursts", None)
    m = d["reference"]; R = pmap(_mean, [(d, m, f, amp, 990 + s, 20) for f, amp in ((0, 0), (DBS_FREQ, DBS_AMP)) for s in range(8)]); d["electrode"]["after"] = {**AFTER, "effect": float(np.mean(R[8:]) - np.mean(R[:8]))}      # how DBS fades after it stops
    return d

# ------------------------------------------------------------------ simulation
class Brain:
    def __init__(self, d, bursts=True):
        self.d = d; self.bursts = bursts          # bursts=False: leave out the burst input of twins that have one
        self.u, self.modes = np.array(d["u"]), d["modes"]; e = d["electrode"]; self.resp = e.get("response"); self.gain = stim_gains(e["coverage"], e["spread"], e["position"]) * (self.resp["scale"] if self.resp else 1.)
    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        if d.get("version") != 2: raise ValueError(f"{path} is not a version-2 twin (made by make_twin.py)")
        return cls(d)
    def save(self, path): json.dump(self.d, open(path, "w"), indent=1)
    def weights(self, mode):
        w = {mode: 1.} if isinstance(mode, str) else dict(mode or {self.d["reference"]: 1.})
        for k in w:
            if k not in self.modes: raise KeyError(f"unknown mode {k!r}; this twin has {list(self.modes)}")
        return w
    def params(self, mode=None, x=0.):
        """Circuit parameters in a mode (name, or {name: weight}: shifts are scaled and added); x = slow beta state (log units)."""
        w = self.weights(mode); u = self.u + sum(v * np.array(self.modes[k]["shift"]) for k, v in w.items())
        return to_params(u + x * np.array(self.modes[max(w, key=lambda k: abs(w[k]))]["axis"]))
    def session(self, seed=0, drift=True): return Session(self, seed, drift)
    def state_for(self, mode, p_beta):
        """Slow state that gives this p_beta in this mode (inverse of the calibrated curve; clipped to its range)."""
        m = self.modes[mode]; return np.interp(np.log(p_beta), m["curve_logpb"], m["curve_x"])
    def simulate(self, schedule, seed=0, drift=True, p_beta_course=None):
        """schedule: list of dicts/tuples (seconds, mode, freq, amp).  p_beta_course: (times s, p_beta) to replay a recorded time course."""
        s = self.session(seed, drift); out = []; t = 0.
        for q in schedule:
            q = dict(zip(("seconds", "mode", "freq", "amp"), q)) if not isinstance(q, dict) else q
            for _ in range(int(round(q["seconds"]))):
                x = None
                if p_beta_course is not None: x = [float(self.state_for(max(self.weights(q["mode"]), key=self.weights(q["mode"]).get), np.interp(t + (j + .5) * CHUNK / 1000, *p_beta_course))) for j in range(1000 // CHUNK)]
                o = s.step(1000, q["mode"], q.get("freq", 0) or 0, q.get("amp", 0) or 0, x=x); o.update(t=t, mode=q["mode"], freq=q.get("freq", 0), amp=q.get("amp", 0)); out.append(o); t += 1
        return dict(t=np.array([o["t"] for o in out]), p_beta=np.array([o["p_beta"] for o in out]), p_beta_lfp=np.array([o["p_beta_lfp"] for o in out]), p_beta_rel=np.array([o["p_beta_rel"] for o in out]), mode=[o["mode"] for o in out],
                    freq=np.array([o["freq"] for o in out]), amp=np.array([o["amp"] for o in out]), x=np.array([o["x"] for o in out]), rates_hz=[o["rates_hz"] for o in out],
                    vgi=np.concatenate([o["vgi"] for o in out]), vsn=np.concatenate([o["vsn"] for o in out]), vge=np.concatenate([o["vge"] for o in out]))
    def lfp(self, vgi):
        """Beta-band (13-35 Hz) signal in the patient's own units (1 kHz), as if recorded from the fitted contact pair."""
        from scipy.signal import firwin2, fftconvolve
        a = self.d["aperiodic"]; W = background(a["offset"], a["exponent"]) / (K_HEALTHY / BETA.sum()); f = np.r_[0, 11, 13, np.arange(14, 35), 35, 37, 500]
        g = np.where((f >= 13) & (f <= 35), np.interp(f, FREQ, W), 0); v = np.asarray(vgi, float); return fftconvolve(v - v.mean(), firwin2(1501, f, g, fs=1000), "same")

class Session:
    """One continuous run of the brain.  drift: let the slow beta state fluctuate as it did in the patient."""
    def __init__(self, brain, seed=0, drift=True, burn_ms=1000):
        self.b, self.drift, self.rng = brain, drift, np.random.default_rng(50_000 + seed); self.z = self.rng.standard_normal(); self.rf = np.random.default_rng(90_000 + seed); self.zf = self.rf.standard_normal(); self.train = BU.Train(130_000 + seed); self.left = 0.
        self.sim = Stepper(seed, stim_gain=brain.gain, r=brain.d["wiring"]); self.sim.step(brain.params(), burn_ms)
    def after(self, w, x, freq, amp, dt):
        """Shift of the slow state that keeps the suppression reached during DBS and lets it fade with time constant tau.  Changes nothing while DBS is
        constant, and nothing in twins whose beta DBS does not lower."""
        a = self.b.d["electrode"].get("after")
        if not a or a["effect"] >= 0: return 0.
        now = a["effect"] * dbs_depth(freq, amp); self.left = now + (self.left - now) * np.exp(-dt / a["on" if now < self.left else "tau"]); gap = min(self.left - now, 0.)
        if gap > -1e-4: return 0.
        m = self.b.modes[max(w, key=lambda k: abs(w[k]))]; X, Y = m["curve_x"], m["curve_logpb"]; return float(np.interp(np.interp(x, X, Y) + gap, Y, X) - np.interp(x, X, X))
    def step(self, ms=1000, mode=None, freq=0., amp=0., x=None):
        """Advance ms.  x: impose the slow state (scalar or one value per 250 ms) instead of drifting.  p_beta: GPi, last 0.95 s; p_beta_lfp: the same at the
        site that was matched to the patient (twins fitted in STN)."""
        w = self.b.weights(mode); D = self.b.modes[max(w, key=lambda k: abs(w[k]))]["dyn"]; k = max(1, int(round(ms / CHUNK))); O, xs = [], []
        for j in range(k):
            rho = D["rho"]**(ms / k / NW); self.z = rho * self.z + np.sqrt(1 - rho**2) * self.rng.standard_normal()
            jit, rf = D.get("jitter", 0.), JITTER_RHO**(ms / k / NW); self.zf = rf * self.zf + np.sqrt(1 - rf**2) * self.rf.standard_normal()
            xx = (np.atleast_1d(x)[min(j, np.size(x) - 1)] if x is not None else (D["sd"] * self.z + jit * self.zf - D.get("bias", .5) * (D["sd"]**2 + jit**2) if self.drift else 0.)); xs.append(xx)
            bu = self.b.modes[max(w, key=lambda k: abs(w[k]))].get("burst") if self.b.bursts else None; cx = self.train.step(bu, int(round(ms / k * 100))) if bu else None
            xx = xx + self.after(w, xx, freq, amp, ms / k / 1000)
            p = self.b.params(w, xx + (bu["x0"] if bu else 0.)); g = drive_gain(self.b.resp, freq, amp)
            if g != 1: p["noise_sd"] *= g; cx = None if cx is None else cx * g
            o = self.sim.step(p, ms / k, freq, amp, cx=cx); o["dbs2"] = float(np.mean(self.sim.last_dbs**2)); O.append(o)
        out = {q: np.concatenate([o[q] for o in O]) for q in ("vgi", "vsn", "vge")}; sp = sum(o["spikes"].astype(float) for o in O)
        out.update(x=float(np.mean(xs)), i_rms=float(np.sqrt(np.mean([o["dbs2"] for o in O]))), rates_hz=dict(zip(("TH", "STN", "GPe", "GPi"), (sp / 10 / ms * 1000).tolist())), p_beta=np.nan, p_beta_rel=np.nan, p_beta_lfp=np.nan)
        if len(out["vgi"]) >= NW:
            v = out["vgi"][-NW:].astype(float); out["p_beta"] = float(np.abs(np.fft.rfft(v - v.mean()))[BETA].sum() * 100); out["p_beta_rel"] = out["p_beta"] / K_HEALTHY; site = self.b.d.get("site", "vgi"); out["p_beta_lfp"] = out["p_beta"] if site == "vgi" else pbeta(out[site][-NW:])
        return out

def pbeta(v): v = np.asarray(v, float); return float(np.abs(np.fft.rfft(v - v.mean()))[BETA].sum() * 100)
def load_emulator(site="vgi"):
    import jax, jax.numpy as jnp
    return jax.tree.map(jnp.array, pickle.load(open(Path(__file__).resolve().parents[1] / ("results/emulator.pkl" if site == "vgi" else "results/emulator_stn.pkl"), "rb")))
