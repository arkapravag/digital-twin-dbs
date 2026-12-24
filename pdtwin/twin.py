"""Twin parameterisation, the `med` variable, simulation summaries and patient targets."""
import numpy as np
from .model import run, base_params, dbs_train
from .patient import window_spectra, FREQ, BETA, NW, HOP

# ---- circuit parameters tuned per hemisphere (OFF medication) -------------------------------
BOUNDS = dict(I_stn=(15, 45), I_gpe=(0, 30), I_gpi=(5, 30), g_gesn=(.2, 3), g_snge=(.05, .9), g_gege=(.1, 2.5),
              g_sngi=(.05, 1), g_gegi=(.1, 2.5), gahp_stn=(5, 40), gt_stn=(.1, 1.5), noise_sd=(0, 20), shared=(0, 1))
NAMES = list(BOUNDS); LO = np.array([b[0] for b in BOUNDS.values()], float); HI = np.array([b[1] for b in BOUNDS.values()], float)
# ---- medication effect, scaled by med in [0, 1] ---------------------------------------------
# d_pd   : reduction of the model's own `pd` variable (moves I_stn, I_gpe, I_gpi by +10,+13,+6 per unit)
# d_syn  : fractional reduction of STN<->GPe coupling (dopamine weakens both synapses)
# d_drive: fractional reduction of the fluctuating (cortical) drive to STN
MED = dict(d_pd=(-.5, 1.), d_syn=(-.5, .7), d_drive=(-.5, .8))
MNAMES = list(MED); MLO = np.array([b[0] for b in MED.values()]); MHI = np.array([b[1] for b in MED.values()])
K_HEALTHY = 107520.0   # p_beta (GPi, original metric) of the unmodified model at pd = 0, transient removed
BURN = 500             # ms discarded: the random initial condition produces a synchronous transient

def to_params(u):                       # unit cube -> parameter dict
    return dict(zip(NAMES, LO + np.clip(u, 0, 1) * (HI - LO)))

def apply_med(p, m, med):
    """Parameters at medication level `med` (0 = OFF, 1 = ON dose recorded in the patient)."""
    q = dict(p); d = med * m["d_pd"]
    q["I_stn"] += 10 * d; q["I_gpe"] += 13 * d; q["I_gpi"] += 6 * d
    for k in ("g_gesn", "g_snge"): q[k] *= 1 - med * m["d_syn"]
    q["noise_sd"] *= 1 - med * m["d_drive"]
    return q

def summarize(o, key="vgi"):
    A = window_spectra(o[key][BURN:].astype(float), 1000); pb = A[:, BETA].sum(1)
    return dict(S=A.mean(0), pb=pb.mean(), cv=pb.std() / pb.mean(), pbw=pb)

# ---- patient target -------------------------------------------------------------------------
def target(feat, ref):
    """Whiten by the OFF-state 1/f background of the same contact and express in model units.
    A signal without any oscillation gives p_beta = K_HEALTHY."""
    psd = 10**ref["ap_off"] * np.maximum(FREQ, 1)**(-ref["ap_exp"])
    bg = np.sqrt(np.pi / 4 * psd * 1000 * NW / 2) * 100
    A = feat["A"] / bg * K_HEALTHY / BETA.sum(); pb = A[:, BETA].sum(1)
    return dict(S=A.mean(0), pb=pb.mean(), cv=pb.std() / pb.mean(), pbw=pb)

def smooth(S):
    s = np.convolve(np.asarray(S, float), [.25, .5, .25], "same"); return s[BETA[:len(s)]]

RATE_OK = dict(stn=(5, 60), gpe=(15, 110), gpi=(40, 140))   # Hz, soft limits
def rate_pen(r):
    p = 0.
    for x, (a, b) in zip(r[1:4], RATE_OK.values()): p += (max(a - x, 0) / 5)**2 + (max(x - b, 0) / 10)**2
    return p

def loss_terms(sim, rate, tgt):
    """p_beta error (5 % scale), spectral shape in 13-35 Hz (0.15 log units), variability, firing rates."""
    a, b = smooth(sim["S"]), smooth(tgt["S"]); a, b = np.log(a / a.mean()), np.log(b / b.mean())
    return np.array([(np.log(sim["pb"] / tgt["pb"]) / .05)**2, np.mean((a - b)**2) / .15**2, .25 * ((sim["cv"] - tgt["cv"]) / .05)**2, rate_pen(rate)])
