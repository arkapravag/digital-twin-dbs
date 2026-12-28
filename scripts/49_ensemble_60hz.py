"""Do the 80 twins of the controller test (47; 8 per patient) show the published rise at 60 Hz that the response was tuned to on other twins (46)?
Log beta power with the 1/f slope put back, GPi, as in 46.  usage: 49_ensemble_60hz.py"""
import sys, pickle, importlib; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]; from multiprocessing import get_context
import numpy as np
R46 = importlib.import_module("46_dbs_response"); SET = [(0, 0), (55, 1000), (60, 1000), (130, 1000), (130, 500)]
if __name__ == "__main__":
    Z = [pickle.load(open(f, "rb")) for f in sorted((ROOT / "results/mab_response/twins").glob("*.pkl"))]; T = [d for z in Z for d in z["twins"]]
    with get_context("spawn").Pool(4) as p: R = np.array(p.map(R46.play, [(d, d["reference"], *x, 6100 + s, 10) for d in T for x in SET for s in range(3)], chunksize=4)).reshape(len(Z), 8, len(SET), 3, 2).mean(3)
    E = R[:, :, 1:] - R[:, :, :1]; b = np.random.default_rng(0).integers(0, len(Z), (5000, len(Z)))
    for j, s in enumerate(SET[1:]):
        x = E[:, :, j, 1].mean(1) / np.log(10); print(s, f"log10 beta power {x.mean():+.3f} [{np.percentile(x[b].mean(1),2.5):+.3f} {np.percentile(x[b].mean(1),97.5):+.3f}] = x{10**x.mean():.2f}, p_beta x{np.exp(E[:,:,j,0].mean()):.2f}, twins above no DBS {np.mean(E[:,:,j,1]>0):.0%}, worse than 130/1000 {np.mean(E[:,:,j,1]>E[:,:,2,1]):.0%} | per patient {x.round(2)}")
