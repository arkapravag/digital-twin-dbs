"""The fake MATLAB engine must hand a controller the same p_beta, current and pulse gaps as the twin itself."""
import sys, os, glob, pickle, tempfile; sys.path.insert(0, ".")
import numpy as np, scipy.io
from pdtwin import fake_matlab as fm
d = pickle.load(open(sorted(glob.glob("results/brains_refined/c2_*.pkl"))[0], "rb"))["twin"]; e = fm.install(d, mode=d["reference"], seed=3); import matlab.engine
assert matlab.engine.start_matlab() is e
def pb(v): x = v.mean(0)[:95000]; f = np.fft.fftfreq(95000, 1e-5); return np.abs(np.fft.fft(x))[(f >= 13) & (f <= 35)].sum()      # calculate_pb_absolute of the controller repo
old = os.getcwd()
with tempfile.TemporaryDirectory() as t:
    os.chdir(t); s = e.b.session(3); s.step(2000, d["reference"])
    for f, a in ((130, 1000), (55, 0), (180, 5000)):
        e.bgn_init(1, 1000, 9, nargout=0); e.bgn_step(f, a, 100000, nargout=2); m = scipy.io.loadmat("bgn_vars.mat"); o = s.step(1000, d["reference"], f, a)
        v = o["vgi"][:950].astype(float); want = np.abs(np.fft.rfft(v))[(np.arange(476) / .95 >= 13) & (np.arange(476) / .95 <= 35)].sum() * 100; assert abs(pb(m["vgi"].astype(float)) / want - 1) < .01, "same p_beta, same continuous brain"
        rms = np.sqrt((m["dbs"][0]**2).mean()); assert abs(rms - a * np.sqrt(30 / round(1e5 / f))) < .02 * a + 1e-9, "RMS current"
    t2 = fm.install([d, d], mode=d["reference"], seed=3); one = [fm.Engine(d, d["reference"], 3), fm.Engine(d, d["reference"], 103)]
    for i in range(4):
        t2.bgn_init(1, 1000, 9); t2.bgn_step(130, 500 * i, 100000); one[i % 2].bgn_step(130, 500 * i, 100000); assert t2.log[-1] == (i % 2, *one[i % 2].log[-1]), "a team takes turns and each member continues its own brain"
    os.chdir(old)
print("controller adapter ok")
