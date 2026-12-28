"""Do twins with beta bursts still respond to DBS like the patient?  Cohort 2 (30 hemispheres) has only mean spectra, no recordings over time, so each patient gets
the burst statistics of one randomly drawn patient of cohort 1 (OFF rest, first half), at their own beta peak in every posture.  Then the electrode coverage is
tuned again on the SEATED effect only; standing and walking stay unseen.  Three twins with the same seeds: without bursts, with bursts, with bursts + new coverage.
usage: 43_bursts_dbs.py run | report"""
import sys, glob, json, pickle, time; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); from multiprocessing import get_context
import numpy as np
from pdtwin.brain import *
from pdtwin import bursts as BU
OUT = ROOT / "results/brains_burst"; Q = ("sit", "stand", "walk"); W = ("without", "bursts", "bursts + coverage"); NS = 8
def play(a): d, m, f, amp, s, hz = a; o = Brain(d).simulate([(1, m, f, amp), (30, m, f, amp)], seed=s, drift=False); v = o["vgi"][1000:].astype(float); return float(o["p_beta"][1:].mean()), np.mean([np.abs(np.fft.rfft(w - w.mean()))[:70] * 100 for w in v.reshape(30, -1)[:, -NW:]], 0), BU.stats(v, hz)
def donors(): return [pickle.load(open(f, "rb")) for f in sorted(OUT.glob("c1_*.pkl"))]
def run():
    D = donors(); assert len(D) == 20; F = sorted(glob.glob(str(ROOT / "results/brains_refined/c2_*.pkl"))); P = sorted({Path(f).stem.split("-")[0] for f in F}); who = dict(zip(P, np.random.default_rng(1).permutation(20)))
    with get_context("spawn").Pool(4) as pool:
        pm = lambda f, J: pool.map(f, J, chunksize=1)
        for f in F:
            g = OUT / Path(f).name
            if g.exists(): continue
            t0 = time.time(); z = pickle.load(open(f, "rb")); c = D[who[Path(f).stem.split("-")[0]]]; hz = {f"off_{q}": BU.peak(z["train"][f"off_{q}"]["S"], FREQ) for q in Q}; T = dict(c["train"]["off_rest"], hz=hz["off_sit"]); d0 = z["twin"]
            d1 = copy_bursts(fit_bursts(d0, {"off_sit": T}, pm), {"off_stand": "off_sit", "off_walk": "off_sit"}, pm, hz=hz); d2 = fit_coverage(d1, [dict(mode="off_sit", ratio=z["test"]["dbs_sit"]["pb"] / z["test"]["off_sit"]["pb"])], pm)
            K = [(w, f"{m}_{q}") for w in W for q in Q for m in ("off", "dbs")]; R = pm(play, [(dict(zip(W, (d0, d1, d2)))[w], "off" + k[3:], *((130, 1000) if k[:3] == "dbs" else (0, 0)), s, hz["off" + k[3:]]) for w, k in K for s in range(NS)])
            pickle.dump(dict(id=z["id"], donor=c["id"], target=T, twin=d2, coverage=(d0["electrode"]["coverage"], d2["electrode"]["coverage"]), sim={k: R[i * NS:][:NS] for i, k in enumerate(K)}), open(g, "wb")); print(z["id"], c["id"], {k: v for k, v in d2["modes"]["off_sit"].get("burst", {}).items()}, d0["electrode"]["coverage"], "->", d2["electrode"]["coverage"], f"{time.time()-t0:.0f}s", flush=True)
    print("DONE")
def report():
    Z = [pickle.load(open(f, "rb")) for f in sorted(OUT.glob("c2_*.pkl"))]; T = [pickle.load(open(ROOT / f"results/brains_refined/c2_{z['id']}.pkl", "rb"))["test"] for z in Z]; ids = np.array([z["id"].split("-")[0] for z in Z]); u = sorted(set(ids)); rng = np.random.default_rng(0); B = [np.concatenate([np.flatnonzero(ids == x) for x in rng.choice(u, len(u))]) for _ in range(5000)]
    ci = lambda x: f"{np.nanmean(x):+.3f} [{np.percentile(v := [np.nanmean(x[b]) for b in B], 2.5):+.3f} {np.percentile(v, 97.5):+.3f}]"; print(len(Z), "hemispheres,", len(u), "patients")
    R = np.array([[np.log(t["dbs_" + q]["pb"] / t["off_" + q]["pb"]) for q in Q] for t in T]); R[R == 0] = np.nan      # PD30 standing: same recording twice in the published data
    pb = lambda z, w, k: np.log(np.mean([r[0] for r in z["sim"][w, k]])); sh = lambda S: np.log(smooth(S[:70]) / smooth(S[:70]).mean()); E = {}; O = {}; S = {}
    for w in W:
        e = np.array([[pb(z, w, "dbs_" + q) - pb(z, w, "off_" + q) for q in Q] for z in Z]); a = abs(e - R); E[w] = np.nanmean(a[:, 1:], 1); O[w] = np.array([np.mean([abs(pb(z, w, "off_" + q) - np.log(t["off_" + q]["pb"])) for q in Q]) for z, t in zip(Z, T)]); S[w] = np.array([np.mean([np.corrcoef(sh(np.mean([r[1] for r in z["sim"][w, "off_" + q]], 0)), sh(t["off_" + q]["S"]))[0, 1] for q in Q]) for z, t in zip(Z, T)])
        L = lambda m: np.mean([[np.mean([r[2][k] for r in z["sim"][w, m + "_sit"]]) for k in ("long", "dur", "cv")] for z in Z], 0); print(f" {w:18s} DBS effect mean {e.mean(0).round(3)} patient {np.nanmean(R, 0).round(3)} | error sit {np.nanmean(a[:,0]):.3f} stand {np.nanmean(a[:,1]):.3f} walk {np.nanmean(a[:,2]):.3f} UNSEEN {E[w].mean():.3f} | p_beta without DBS error {O[w].mean():.3f}, spectrum r {np.median(S[w]):.2f} | sitting: long bursts/min, duration, cv: off {L('off').round(2)} DBS {L('dbs').round(2)}")
    print(" donors' long/min, duration, cv", np.mean([[z["target"][k] for k in ("long", "dur", "cv")] for z in Z], 0).round(2), "| copy seated", np.nanmean(abs(R[:, 1:] - R[:, :1])).round(3))
    for w in W[1:]: print(f" {w} - without: unseen DBS error {ci(E[w]-E['without'])} | p_beta error {ci(O[w]-O['without'])} | spectrum r {ci(S[w]-S['without'])}")
if __name__ == "__main__": dict(run=run, report=report)[sys.argv[1]]()
