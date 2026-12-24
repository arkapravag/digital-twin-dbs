"""Per-mode features (rest / hold / move, OFF / ON) for the contact pairs chosen in 02_patient_features.py -> data/modes.pkl"""
import sys, glob, re, pickle, os; sys.path.insert(0, ".")
from multiprocessing import Pool
from pdtwin.patient import *
def task(p, pair):
    d = np.load(p, allow_pickle=True); c = [str(k) for k in d["contacts"]]; side, ab = pair.split(":"); a, b = ab.split("-")
    i = {k.split("-")[-1]: j for j, k in enumerate(c) if side in k}; x = d["x_uV"][i[a]] - d["x_uV"][i[b]]; sf = float(d["sf"]); n0 = 0; X, K = [], []
    for t0, du in d["seg"]:
        n = int(round(du * sf)); s = x[n0:n0 + n]; n0 += n
        if n < 5 * sf: continue
        y, ok = preprocess(s, sf, d["bad"].reshape(-1, 2) if d["bad"].size else None, t0); X.append(y); K.append(ok)
    return np.concatenate(X), np.concatenate(K)
def one(h):
    out = {}; ref = h["rec"]["fit", "OFF"]
    for (ses, med), f in h["rec"].items(): out[("rest" if ses == "fit" else "rest2"), med] = f["A"]
    for med in ("OFF", "ON"):
        for t in ("Hold", "Move"):
            for p in glob.glob(f"data/raw_task/{h['sub']}_{t}[LR]_Med{med.capitalize()}.npz"):
                x, ok = task(p, h["pair"])
                if ok.sum() > 40 * FS: out[t.lower(), med] = window_spectra(x, valid=ok)
    return dict(id=h["id"], sub=h["sub"], ap_off=ref["ap_off"], ap_exp=ref["ap_exp"], A={k: v for k, v in out.items() if len(v) >= 40})
if __name__ == "__main__":
    H = pickle.load(open("data/patients.pkl", "rb"))
    with Pool(4) as p: O = p.map(one, H, chunksize=1)
    pickle.dump(O, open("data/modes.pkl", "wb")); L = lambda A: np.log(A[:, BETA].sum(1).mean()); M = [("rest2", "OFF"), ("hold", "OFF"), ("move", "OFF"), ("rest", "ON"), ("rest2", "ON"), ("hold", "ON"), ("move", "ON")]
    print("mode, n, median log p_beta change vs OFF rest, median |change|; |half1-half2|")
    for m in M:
        e = [L(o["A"][m]) - L(o["A"]["rest", "OFF"]) for o in O if m in o["A"]]; q = [abs(L(o["A"][m][:len(o["A"][m]) // 2]) - L(o["A"][m][len(o["A"][m]) // 2:])) for o in O if m in o["A"]]
        print(m, len(e), np.median(e).round(3), np.median(np.abs(e)).round(3), np.median(q).round(3))
