"""Fresh-seed validation of fitted twins against (a) the recording used for fitting and
(b) the patient's second, unseen recording.  usage: 05_validate.py <tag>"""
import sys, pickle; sys.path.insert(0, ".")
from multiprocessing import Pool
import numpy as np
from pdtwin.twin import *
SEEDS = range(50_000, 50_006)
def f(a):
    b, med, s = a; o = run(apply_med(b["params"], b["med"], med), tmax=10_500, seed=s); z = summarize(o)
    return z["S"][:70], z["cv"], z["pb"], o["rate"]
if __name__ == "__main__":
    tag = sys.argv[1]; F = pickle.load(open(f"results/fit_{tag}.pkl", "rb"))["fits"]; H = {h["id"]: h for h in pickle.load(open("data/patients.pkl", "rb"))}
    J = [(b, m, s) for b in F for m in (0, 1) for s in SEEDS]
    with Pool(4) as p: R = p.map(f, J, chunksize=4)
    n = len(SEEDS); rows = []
    for i, b in enumerate(F):
        h = H[b["id"]]["rec"]; ref = h["fit", "OFF"]
        for m, st in ((0, "OFF"), (1, "ON")):
            r = R[(2 * i + m) * n:(2 * i + m + 1) * n]; S = np.mean([q[0] for q in r], 0); pb = np.mean([q[2] for q in r])
            d = dict(id=b["id"], state=st, sim=pb, sim_sd=np.std([q[2] for q in r]), S=S, cv=np.mean([q[1] for q in r]), rate=np.mean([q[3] for q in r], 0))
            for ses in ("fit", "test"):
                if (ses, st) in h:
                    t = target(h[ses, st], ref); d[ses] = t["pb"]; d[ses + "_cv"] = t["cv"]; d[ses + "_S"] = t["S"][:70]
                    a, c = smooth(S), smooth(t["S"]); d[ses + "_r"] = np.corrcoef(np.log(a), np.log(c))[0, 1]
                    fb = FREQ[BETA]; d[ses + "_pk"] = fb[c.argmax()]; d["sim_pk"] = fb[a.argmax()]
            rows.append(d)
    pickle.dump(rows, open(f"results/val_{tag}.pkl", "wb"))
    g = lambda k, st=None: np.array([r.get(k, np.nan) for r in rows if st in (None, r["state"])], float)
    err = lambda a, b: 100 * np.abs(np.log(a / b))
    print(f"== {tag}: |log p_beta error| in % : median / 90th pct / Pearson r (log)")
    for st in ("OFF", "ON"):
        for ses in ("fit", "test"):
            a, t = g("sim", st), g(ses, st); k = np.isfinite(t); e = err(a[k], t[k])
            line = f"{st:3s} {ses:4s} n={k.sum()}  twin {np.median(e):5.1f} / {np.percentile(e,90):5.1f} / r={np.corrcoef(np.log(a[k]),np.log(t[k]))[0,1]:.2f}"
            if ses == "test":
                fs = g("fit", st); q = k & np.isfinite(fs); lt = np.log(t[q]); loo = np.array([lt[np.arange(len(lt)) != i].mean() for i in range(len(lt))])
                line += f" | patient's own other recording {np.median(err(fs[q],t[q])):.1f} | cohort mean {np.median(100*abs(loo-lt)):.1f}"
            print(line)
    D = lambda k: np.log(g(k, "ON") / g(k, "OFF")); k = np.isfinite(D("fit")); j = np.isfinite(D("test"))
    print(f"ON/OFF log-ratio: r fit {np.corrcoef(D('sim')[k], D('fit')[k])[0,1]:.2f}  r test {np.corrcoef(D('sim')[j], D('test')[j])[0,1]:.2f} | own other recording r {np.corrcoef(D('fit')[j&k], D('test')[j&k])[0,1]:.2f}")
    big = g("fit") > 1.4 * K_HEALTHY
    print(f"spectrum corr 13-35 Hz median fit {np.nanmedian(g('fit_r')):.2f}; strong-beta states (n={big.sum()}): {np.median(g('fit_r')[big]):.2f}, peak error {np.median(abs(g('sim_pk')-g('fit_pk'))[big]):.1f} Hz")
    print(f"window CV: patient {np.nanmedian(g('fit_cv')):.2f} twin {np.median(g('cv')):.2f}; rates STN/GPe/GPi median {np.median([r['rate'][1:] for r in rows],0).round()}")
