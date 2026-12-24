"""Select one bipolar contact pair per hemisphere and compute p_beta features for all recordings.

Contact choice uses only the fitting recording (Hold/Rest task, OFF state; ON if OFF is missing):
the pair with the largest beta peak above the 1/f background.  Move-task rest = held-out session.
"""
import sys, re, glob, pickle; sys.path.insert(0, ".")
from multiprocessing import Pool
from pdtwin.patient import *
def one(sub):
    R = {}
    for p in glob.glob(f"data/raw_lfp/{sub}_*.npz"):
        t, m = re.search(r"_(Hold|Move|Rest)[LR]?_Med(On|Off)", p).groups()
        ses = "test" if t == "Move" else "fit"
        R[ses, m.upper()] = {k: features(*v) for k, v in load(p).items() if v[1].mean() > .3}
    out = []
    for side in ("left", "right"):
        ref = R.get(("fit", "OFF"))
        if not ref: continue
        c = {k: v for k, v in ref.items() if k.startswith(side)}
        if not c: continue
        best = max(c, key=lambda k: c[k]["peak_h"])
        out.append(dict(id=f"{sub[4:]}-{side[0].upper()}", sub=sub, side=side, pair=best,
                        rec={k: v[best] for k, v in R.items() if best in v}))
    return out
if __name__ == "__main__":
    subs = sorted({re.search(r"sub-\w+?(?=_)", p)[0] for p in glob.glob("data/raw_lfp/*.npz")})
    with Pool(4) as p: H = sum(p.map(one, subs, chunksize=1), [])
    pickle.dump(H, open("data/patients.pkl", "wb"))
    print("id pair | rho=pb/pb_ap(OFF): fit OFF, ON, test OFF, ON | peak OFF ON | height | CV | valid")
    for h in H:
        r = h["rec"]; ap = r["fit", "OFF"]["pb_ap"]; g = lambda s, k, q=1: f"{r[s][k]/q:5.2f}" if s in r else "   - "
        S = [("fit", "OFF"), ("fit", "ON"), ("test", "OFF"), ("test", "ON")]
        print(h["id"], h["pair"].split(":")[1], "|", *[g(s, "pb_mean", ap) for s in S], "|", *[g(s, "peak_hz") for s in S[:2]], "|",
              *[g(s, "peak_h") for s in S[:2]], "|", *[g(s, "pb_cv") for s in S[:2]], "|", *[g(s, "valid") for s in S])
