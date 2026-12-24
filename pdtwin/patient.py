"""Patient LFP -> p_beta features, using the same p_beta definition as the BGT repository.

Windows are 0.95 s, as in calculate_pb_absolute().  sum|FFT| grows with sampling rate, so
everything is rescaled to the 100 kHz of the model (factor 1e5/fs).
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly, welch
FS = 1000; NW = 950; HOP = 475
FREQ = np.arange(NW // 2 + 1) * FS / NW
BETA = (FREQ >= 13) & (FREQ <= 35)

def window_spectra(x, fs=FS, valid=None):
    """|FFT| (model-equivalent units: input units * 1e5 Hz) of 0.95 s windows."""
    W = [];
    for k in range(0, len(x) - NW + 1, HOP):
        if valid is not None and not valid[k:k + NW].all(): continue
        w = x[k:k + NW]; W.append(np.abs(np.fft.rfft(w - w.mean())))
    return np.array(W) * (1e5 / fs)

def aperiodic(x, fs=FS, valid=None, rng=(3, 45)):
    """specparam 1/f fit; returns (offset, exponent, list of peaks[cf, height(log10), bw])."""
    from specparam import SpectralModel
    if valid is not None: x = x[valid]
    f, P = welch(x, fs, nperseg=2 * fs)
    m = SpectralModel(peak_width_limits=(2, 14), max_n_peaks=6, min_peak_height=0.05, verbose=False)
    m.fit(f, P, list(rng))
    r = m.results
    try: ap, pk = r.params.aperiodic.params, r.params.periodic.params
    except AttributeError: ap, pk = m.get_params("aperiodic"), m.get_params("peak")
    return float(ap[0]), float(ap[1]), np.atleast_2d(pk).reshape(-1, 3), f, P

def ap_pbeta(off, exp):
    """Expected p_beta of a Gaussian signal having only the 1/f component."""
    psd = 10**off * FREQ[BETA]**(-exp)            # E|X|^2 = psd*fs*N/2 ; E|X| = sqrt(pi/4 * E|X|^2)
    return float(np.sqrt(np.pi / 4 * psd * FS * NW / 2).sum() * 1e5 / FS)

def preprocess(x, sf, bad=None, t0=0.0):
    x = resample_poly(x.astype(float), 1, int(round(sf / FS)))
    x = sosfiltfilt(butter(4, 1, "high", fs=FS, output="sos"), x)
    ok = np.ones(len(x), bool); ok[:500] = ok[-500:] = False
    for on, du in (bad if bad is not None else []):
        ok[max(0, int((on - t0) * FS)):max(0, int((on - t0 + du) * FS))] = False
    s = 1.4826 * np.median(np.abs(x[ok] - np.median(x[ok])))
    for k in np.flatnonzero(np.abs(x) > 8 * s): ok[max(0, k - 200):k + 200] = False
    return x, ok

def load(path):
    """dict: 'left:0-1' -> (signal uV @1 kHz, valid mask) for adjacent, non-flagged contacts."""
    d = np.load(path, allow_pickle=True); X, c, g = d["x_uV"], list(map(str, d["contacts"])), d["good"]
    bad = d["bad"].reshape(-1, 2) if d["bad"].size else None; out = {}
    for side in ("left", "right"):
        i = [k for k, n in enumerate(c) if side in n]
        for p, q in zip(i[:-1], i[1:]):
            if g[p] and g[q]:
                out[f"{side}:{c[p].split('-')[-1]}-{c[q].split('-')[-1]}"] = preprocess(X[p] - X[q], float(d["sf"]), bad, float(d["t0"]))
    return out

def features(x, ok):
    A = window_spectra(x, valid=ok); pb = A[:, BETA].sum(1)
    off, ex, pk, f, P = aperiodic(x, valid=ok)
    bp = pk[(pk[:, 0] >= 13) & (pk[:, 0] <= 35)] if pk.size else pk
    best = bp[bp[:, 1].argmax()] if len(bp) else np.array([np.nan, 0, np.nan])
    return dict(A=A, pb=pb, pb_mean=pb.mean(), pb_cv=pb.std() / pb.mean(), ap_off=off, ap_exp=ex, pb_ap=ap_pbeta(off, ex),
                peak_hz=best[0], peak_h=best[1], n_win=len(pb), valid=ok.mean())
