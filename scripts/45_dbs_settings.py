"""Do the twins respond to OTHER DBS settings like patients do?  The twins were fitted at one clinical setting (taken as 130 Hz, 1000 uA/cm2).  Openly published
numbers from other patients (results/dbs_settings/published.json) give beta power at 60 / 130 / 185 Hz and at stepwise amplitudes.  Population comparison: the 30
twins of cohort 2 against those patients.  Twin spectra are flat without beta, so patients' 1/f slope is put back before power is taken.
usage: 45_dbs_settings.py run | report"""
import sys, glob, json, pickle; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); from multiprocessing import get_context
import numpy as np
from pdtwin.brain import *
OUT = ROOT / "results/dbs_settings"; NS, SEC, EXP = 4, 20, 1.37           # EXP: median 1/f exponent of cohort 1, OFF
SET = [(130, 0)] + [(130, a) for a in (125, 250, 500, 675, 750, 1000, 1250, 1500, 1750)] + [(60, a) for a in (250, 500, 1000, 1500)] + [(90, 500), (90, 1000)] + [(185, a) for a in (125, 250, 500, 750, 1000, 1250, 1500)]
def play(a):
    d, m, f, amp, s = a; o = Brain(d).simulate([(2, m, f, amp), (SEC, m, f, amp)], seed=s, drift=False); r = []
    for k in ("vgi", "vsn"): v = o[k][2000:].astype(float).reshape(SEC, -1)[:, -NW:]; F = np.abs(np.fft.rfft(v - v.mean(1, keepdims=True), axis=1))[:, :70]; r += [F.mean(0), (F**2).mean(0)]
    return np.array(r, np.float32)
def run():
    with get_context("spawn").Pool(4) as pool:
        for w, pat in (("plain", "results/brains_refined/c2_*.pkl"), ("bursts", "results/brains_burst/c2_*.pkl")):
            g = OUT / f"twins_{w}.pkl"
            if g.exists(): continue
            D = []
            for f in sorted(glob.glob(str(ROOT / pat))):
                z = pickle.load(open(f, "rb")); d = z["twin"]
                if w == "bursts": d["electrode"]["coverage"] = z["coverage"][0]                # electrode as first fitted
                D.append((z["id"], d))
            R = pool.map(play, [(d, "off_sit", *x, 4000 + s) for _, d in D for x in SET for s in range(NS)], chunksize=4)
            pickle.dump(dict(ids=[i for i, _ in D], settings=SET, spec=np.array(R).reshape(len(D), len(SET), NS, 4, 70).mean(2)), open(g, "wb")); print(w, "done", flush=True)
def report():
    P = json.load(open(OUT / "published.json")); f = FREQ[:70]; b = BETA[:70]; W = np.where(f > 0, np.maximum(f, 1.)**-EXP, 0)
    S = P["stanford2015"]; g = np.array(S["freq_hz"]); q = (g >= 13) & (g <= 35); lr = lambda k: np.array([np.log10(np.mean(np.array(v[k])[q]) / np.mean(np.array(v["base"])[q])) for v in S["spectra"].values()]); p130, p60 = lr("d130"), lr("d60")
    bs = lambda x, n=5000: (lambda m: f"{x.mean():+.3f} [{np.percentile(m,2.5):+.3f} {np.percentile(m,97.5):+.3f}]")(x[np.random.default_rng(0).integers(0, len(x), (n, len(x)))].mean(1)); print("log10 beta power (13-35 Hz), DBS / no DBS;  mean [95% CI over hemispheres]")
    print(f" patients, traced: 130 Hz 2 V {bs(p130)} (table {S['table1_beta_log10']['130Hz 2V']}) | 60 Hz 2 V {bs(p60)} (table {S['table1_beta_log10']['60Hz 2V']}) | 60 worse than 130 in {np.sum(p60>p130)}/14, 60 above no DBS in {np.sum(p60>0)}/14")
    for w in ("plain", "bursts"):
        g = OUT / f"twins_{w}.pkl"
        if not g.exists(): continue
        z = pickle.load(open(g, "rb")); X = z["spec"]; ix = {s: i for i, s in enumerate(z["settings"])}
        for site, k in (("GPi", 0), ("STN", 2)):
            pw = (X[:, :, k + 1] * W * b).sum(-1); am = X[:, :, k][:, :, b].sum(-1); L = lambda s, v=pw: np.log10(v[:, ix[s]] / v[:, ix[130, 0]]); print(f"== twins {w}, {site} ({len(X)} hemispheres)")
            print("  130/1000", bs(L((130, 1000))), "| 130/675", bs(L((130, 675))), "(patients 1.35 V: -0.155) | 60/1000", bs(L((60, 1000))), f"| 60 worse than 130 in {np.mean(L((60,1000))>L((130,1000))):.0%}, above no DBS in {np.mean(L((60,1000))>0):.0%}")
            print("  p_beta ratio (geometric mean) by setting:", {f"{s[0]}/{s[1]}": round(float(np.exp(np.log(am[:, i] / am[:, 0]).mean())), 2) for s, i in ix.items() if s[1]})
            r = lambda hz, A: np.array([np.median(10 ** L((hz, a))) for a in A]); print("  amplitude, 130 Hz: power ratio (median)", dict(zip((250, 500, 750, 1000, 1250, 1500, 1750), r(130, (250, 500, 750, 1000, 1250, 1500, 1750)).round(2))), "| Berlin 0.5-2.5 mA", (np.array(P["berlin2022"]["beta"][1:]) / P["berlin2022"]["beta"][0]).round(2), "| London 1-3.5 V", np.array(P["london2011"]["peak_pct"]) / 100)
            print("  amplitude, 185 Hz: dB (median)", (10 * np.log10(r(185, (125, 250, 500, 750, 1000, 1250, 1500)))).round(2), "| Stanford 0.25-3 V", P["stanford2012"]["dB"])
if __name__ == "__main__": dict(run=run, report=report)[sys.argv[1]]()
