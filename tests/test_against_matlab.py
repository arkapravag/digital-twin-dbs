"""Replay the MATLAB runs stored in the author's repositories and compare voltages.
usage: test_against_matlab.py [folder holding clones of bgt-model-optimization and deep-brain-stimulation; default: next to this repo]"""
import sys, time; sys.path.insert(0, str(__import__("pathlib").Path(__file__).parents[1]))
import numpy as np, scipy.io as sio
from pdtwin.model import *
ROOT = sys.argv[1] if len(sys.argv) > 1 else str(__import__("pathlib").Path(__file__).resolve().parents[2])
for f in [ROOT + "/bgt-model-optimization/bgn_vars.mat",
          ROOT + "/deep-brain-stimulation/BGN/modulating_frequency_then_current_cmab/bgn_vars.mat"]:
    d = sio.loadmat(f); pd = d["pd"].item(); v0 = np.concatenate([d[k][:, 0] for k in ("v1", "v2", "v3", "v4")])
    t = time.time()
    o = run(base_params(pd), d["tmax"].item(), dbs=d["dbs"][0], v0=v0, r=d["r"][:, 0], Istim=d["Istim"][0], full=True, dec=1)
    print(f"pd={pd} {time.time()-t:.2f}s")
    for j, k in enumerate(("vth", "vsn", "vge", "vgi")):
        A = d[k].T; E = np.abs(A - o["V"][:, 10*j:10*j+10]); bad = np.flatnonzero(E.max(1) > 1)
        print(f"  {k}: max|err| first 100 ms {E[:10000].max():.2e}  whole run {E.max():.2e} mV; diverges>1mV at {bad[0]/100 if len(bad) else None} ms")
    print("  p_beta MATLAB %.0f  port %.0f" % (p_beta(d["vgi"].mean(0)[:95000]), p_beta(o["vgi"][:95000])))
