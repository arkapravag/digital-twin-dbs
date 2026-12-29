"""Why does fast on/off DBS lower beta so little (51)?  Fixed patterns, no feedback, 130 Hz, on half of the time, in the three strongest responders (4 twins each,
60 s).  p_beta as usual, and with a Hann window (a sudden shift of the GPi mean leaks into 13-35 Hz without a window).  usage: 54_switching.py"""
import sys, pickle, importlib; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]; from multiprocessing import get_context
import numpy as np
A = importlib.import_module("51_adaptive"); T = 60; n = T * 10; t = np.arange(n)
sq = lambda per: 1000. * (t % per < per // 2); ramp = lambda x, k: np.convolve(np.r_[np.zeros(k - 1), x], np.ones(k) / k, "valid")
POL = {"constant 0": 0., "constant 500": 500., "constant 1000": 1000., "on/off, 1 s cycle": sq(10), "1 s cycle, 0.3 s ramps": ramp(sq(10), 3), "on/off, 4 s cycle": sq(40), "4 s cycle, 1 s ramps": ramp(sq(40), 10), "on/off, 20 s cycle": sq(200)}
if __name__ == "__main__":
    J = [(d, p, 820, T) for q in ("PD21", "PD22", "PD24") for d in pickle.load(open(A.IN / f"c2_{q}-L.pkl", "rb"))["twins"][:4] for p in POL.values()]
    with get_context("spawn").Pool(4) as pool: R = pool.map(A.play, J, chunksize=1)
    h = np.hanning(950); L = np.array([(np.log(r[0]).mean(), np.log(np.abs(np.fft.rfft((w - w.mean(1, keepdims=True)) * h, axis=1))[:, A.BETA].sum(1)).mean()) for r in R for w in [r[3].reshape(-1, 1000)[:, -950:].astype(float)]]).reshape(12, len(POL), 2); D = L - L[:, :1]
    for i, k in enumerate(POL): print(f"{k:24s} p_beta x{np.exp(D[:, i, 0].mean()):.2f} | windowed x{np.exp(D[:, i, 1].mean()):.2f} | share of the constant-1000 effect {D[:, i, 0].mean()/D[:, 2, 0].mean():.0%} / {D[:, i, 1].mean()/D[:, 2, 1].mean():.0%}")
