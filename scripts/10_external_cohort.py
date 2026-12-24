"""Out-of-cohort test: run the frozen fit_patient.py on zenodo 10078352 (21 patients, other centre).
usage: 10_external_cohort.py <folder with extracted .mat files>
Uses the more affected STN (MASTN) of every patient with OFF and ON recordings in dataset 2."""
import sys, glob, re, subprocess, tempfile, os
import numpy as np, scipy.io as sio
FS = {1: 5000, 2: 5000, 3: 5000, 4: 5000, 7: 10204, 18: 8333, 20: 5000}
D = os.path.abspath(sys.argv[1])
for i in range(1, 22):
    f = {s: f"{D}/P{i}_2_{s}_MASTN.mat" for s in ("OFF", "ON")}
    if not all(map(os.path.exists, f.values())) or os.path.exists(f"results/external/P{i}.json"): continue
    with tempfile.TemporaryDirectory() as t:
        for s, p in f.items():
            m = sio.loadmat(p); np.save(f"{t}/{s}.npy", next(v for k, v in m.items() if k[0] != "_").squeeze().astype(float))
        r = subprocess.run([sys.executable, "fit_patient.py", "--off", f"{t}/OFF.npy", "--on", f"{t}/ON.npy", "--fs", str(FS.get(i, 10417)), "--out", f"results/external/P{i}.json"], capture_output=True, text=True)
        print(f"P{i}", "ok" if r.returncode == 0 else r.stderr.strip()[-300:], flush=True)
print("DONE", flush=True)
