"""Fit and test v2 twins on held-out data.  usage: 22_validate_brains.py fit | report
Cohort 1 (ds004998, one hemisphere per patient): fitted on the FIRST half of rest/hold/move OFF and rest/hold ON; tested on the second
halves, on a separate later rest session, and on moving-ON (never shown: predicted by adding the on_rest and off_move shifts).
Cohort 2 (zenodo 19371521): fitted on sit/stand/walk OFF + DBS while SITTING; tested on DBS while standing and walking."""
import sys, pickle, time, glob; from pathlib import Path; sys.path.insert(0, ".")
from multiprocessing import get_context
import numpy as np
from pdtwin.brain import *
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "results/brains"); ND = 5
def play(a):
    d, sch, seed, drift, course = a; o = Brain(d).simulate(sch, seed=seed, drift=drift, p_beta_course=course); n = len(o["p_beta"])
    A = [np.abs(np.fft.rfft(w - w.mean()))[:70] * 100 for w in o["vgi"].astype(float).reshape(n, -1)[:, -NW:]]; return o["p_beta"], np.mean(A, 0)
def jobs():
    O = pickle.load(open("data/modes.pkl", "rb")); G = pickle.load(open("results/gait_cohort.pkl", "rb")); a, seen = [], set()
    for i, o in enumerate(sorted(O, key=lambda o: (-len(o["A"]), hash(o["id"][-1]) * 0 + (sum(map(ord, o["id"])) % 2)))):
        if o["sub"] in seen: continue
        seen.add(o["sub"]); a.append((1, o["id"], o))
    b = [(2, h, x) for h, x in G.items() if all(x.get((m, q)) is not None for m in ("OFF", "DBS") for q in ("sit", "stand", "walk"))]
    r = []
    while a or b: r += b[:2] + a[:1]; a, b = a[1:], b[2:]
    return r
FIT1 = [("rest", "OFF"), ("hold", "OFF"), ("move", "OFF"), ("rest", "ON"), ("hold", "ON")]; nm = lambda m: f"{m[1].lower()}_{m[0]}"
if __name__ == "__main__" and sys.argv[1] == "fit":
    with get_context("spawn").Pool(4) as pool:
        em = load_emulator(); pm = lambda f, J: pool.map(f, J, chunksize=4)
        for co, id, o in jobs():
            f = OUT / f"c{co}_{id}.pkl"
            if f.exists(): continue
            t0 = time.time()
            if co == 1:
                tg = lambda A: make_target(A, o["ap_off"], o["ap_exp"]); h = {m: len(A) // 2 for m, A in o["A"].items()}; T = {nm(m): tg(o["A"][m][:h[m]]) for m in FIT1 if m in o["A"]}
                te = {nm(m): tg(o["A"][m][h[m]:]) for m in FIT1 if m in o["A"]}; te.update({nm(m): tg(o["A"][m]) for m in (("rest2", "OFF"), ("rest2", "ON"), ("move", "ON")) if m in o["A"]})
                d = fit_brain(T, em, pm); d["aperiodic"] = dict(offset=o["ap_off"], exponent=o["ap_exp"]); d["id"] = id; J, K = [], []
                for m in te:
                    mode = m.replace("rest2", "rest") if m != "on_move" else {"on_rest": 1, "off_move": 1}
                    if any(k not in d["modes"] for k in ([mode] if isinstance(mode, str) else mode)): continue
                    for s in range(4): J.append((d, [(40, mode)], s, True, None)); K.append((m, "free"))
                    if m == "on_move": J += [(d, [(40, "on_rest")], s, True, None) for s in range(4)]; K += [(m, "medonly")] * 4
                p = te["off_rest"]["pbw"][::2]; g = np.exp(-.5 * (np.arange(-4, 5) / 1.5)**2); lp = np.log(p); c = np.exp(np.convolve(np.pad(lp, 4, "edge"), g / g.sum(), "valid")); n = min(120, int(len(p) * .95))
                J += [(d, [(n, "off_rest")], 70 + s, False, ((np.arange(len(p)) + .5) * .95, c)) for s in range(3)]; K += [("off_rest", "replay")] * 3
            else:
                S = lambda c: np.r_[o[c], np.zeros(406)] * K_HEALTHY / BETA.sum(); tg = lambda c: dict(S=S(c), pb=float(S(c)[BETA].sum()), cv=.17)
                T = {f"off_{q}": tg(("OFF", q)) for q in ("sit", "stand", "walk")}; te = {f"{m.lower()}_{q}": tg((m, q)) for m in ("OFF", "DBS") for q in ("sit", "stand", "walk")}
                d = fit_brain(T, em, pm, dbs=[dict(mode="off_sit", ratio=te["dbs_sit"]["pb"] / T["off_sit"]["pb"])]); d["id"] = id
                J = [(d, [(20, f"off_{q}", *((130, 1000) if m == "dbs" else (0, 0)))], s, False, None) for q in ("sit", "stand", "walk") for m in ("off", "dbs") for s in range(ND)]; K = [(f"{m}_{q}", "free") for q in ("sit", "stand", "walk") for m in ("off", "dbs") for s in range(ND)]
            R = pool.map(play, J, chunksize=1); out = {}
            for k, r in zip(K, R): out.setdefault(k, []).append(r)
            pickle.dump(dict(id=id, cohort=co, twin=d, train=T, test=te, sim=out), open(f, "wb")); print(co, id, f"loss {d['loss_per_mode']:.1f} cov {d['electrode']['coverage']:.2f} {time.time()-t0:.0f}s", flush=True)
    print("DONE")
if __name__ == "__main__" and sys.argv[1] == "report":
    E = lambda x: f"{100*np.median(np.abs(x)):.1f}% (90th pct {100*np.percentile(np.abs(x),90):.0f}%, n={len(x)})"; m_ = lambda z, k, w="free": np.mean([r[0].mean() for r in z["sim"][k, w]])
    Z = [pickle.load(open(f, "rb")) for f in sorted(OUT.glob("c1_*.pkl"))]; sh = lambda S: np.log(smooth(S) / smooth(S).mean())
    if Z:
        print(f"COHORT 1: {len(Z)} patients"); L = lambda a, b: np.log(a / b)
        for k in ("off_rest", "off_hold", "off_move", "on_rest", "on_hold", "off_rest2", "on_rest2", "on_move"):
            z = [q for q in Z if (k, "free") in q["sim"]]; 
            if not z: continue
            ref = (lambda q: q["train"][k.replace("2", "")]["pb"]) if k != "on_move" else None
            print(f" {k:10s} twin vs unseen {E([L(m_(q,k), q['test'][k]['pb']) for q in z])}", "| patient's own fitted half vs unseen " + E([L(ref(q), q["test"][k]["pb"]) for q in z]) if ref else "| ON-rest twin, no movement shift " + E([L(m_(q, k, "medonly"), q["test"][k]["pb"]) for q in z]),
                  f"| spectrum r {np.median([np.corrcoef(sh(np.mean([r[1] for r in q['sim'][k,'free']],0)), sh(q['test'][k]['S'][:70]))[0,1] for q in z]):.2f}")
        cv = [[np.mean([np.log(r[0]).std() for r in q["sim"][k, "free"]]), np.log(q["test"][k]["pbw"][::2]).std()] for q in Z for k in ("off_rest", "on_rest") if (k, "free") in q["sim"]]; cv = np.array(cv)
        sm = lambda x: np.convolve(x, np.ones(5) / 5, "valid"); sl = np.array([[np.mean([sm(np.log(r[0])).std() for r in q["sim"][k, "free"]]), sm(np.log(q["test"][k]["pbw"][::2])).std()] for q in Z for k in ("off_rest", "on_rest") if (k, "free") in q["sim"]])
        print(f" variability (1 s windows): twin {np.median(cv[:,0]):.3f} patient {np.median(cv[:,1]):.3f} r={np.corrcoef(cv.T)[0,1]:.2f} | slow swings (5 s): twin {np.median(sl[:,0]):.3f} patient {np.median(sl[:,1]):.3f} r={np.corrcoef(sl.T)[0,1]:.2f}")
        rc = []
        for q in Z:
            p = np.log(q["test"]["off_rest"]["pbw"][::2]); 
            for r in q["sim"]["off_rest", "replay"]: t = np.arange(len(r[0])) + .5; rc.append((q["id"], np.corrcoef(sm(np.log(r[0])), sm(np.interp(t, (np.arange(len(p)) + .5) * .95, p)))[0, 1]))
        print(f" replay of a recorded time course: 5-s smoothed correlation median {np.median([r[1] for r in rc]):.2f}, IQR {np.percentile([r[1] for r in rc],[25,75]).round(2)}")
    Z = [pickle.load(open(f, "rb")) for f in sorted(OUT.glob("c2_*.pkl"))]
    if Z:
        print(f"COHORT 2: {len(Z)} hemispheres, {len({q['id'].split('-')[0] for q in Z})} patients. log p_beta(DBS)/p_beta(no DBS)")
        for s in ("sit", "stand", "walk"):
            print(f" OFF {s}: p_beta error {E([np.log(m_(q,'off_'+s)/q['test']['off_'+s]['pb']) for q in Z])}")
        re = {s: np.array([np.log(q["test"]["dbs_" + s]["pb"] / q["test"]["off_" + s]["pb"]) for q in Z]) for s in ("sit", "stand", "walk")}
        for s in ("sit", "stand", "walk"):
            tw = np.array([np.log(m_(q, "dbs_" + s) / m_(q, "off_" + s)) for q in Z]); pb = np.array([np.log(m_(q, "dbs_" + s) / q["test"]["dbs_" + s]["pb"]) for q in Z]); g = re[s] - np.array([np.median(np.delete(re[s], i)) for i in range(len(Z))])
            print(f" DBS {s:5s} [{'fitted' if s=='sit' else 'UNSEEN'}] effect: twin {np.exp(np.median(tw)):.2f} real {np.exp(np.median(re[s])):.2f}, r={np.corrcoef(tw,re[s])[0,1]:.2f}, error {E(tw-re[s])} | real seated effect copied {E(re['sit']-re[s])} | group median {E(g)} | no effect {E(re[s])} | absolute p_beta {E(pb)}")
