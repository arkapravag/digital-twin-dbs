"""The search tool: same trials and choice as the tested research version (56), finds the best setting of a synthetic brain, respects limits, units and bad input."""
import sys, glob, json, pickle, subprocess, tempfile; from pathlib import Path; sys.path.insert(0, ".")
import numpy as np
from pdtwin.search import Search, reader, PRIOR
from pdtwin.brain import Brain
# 1. a saved run of scripts/56, first 40 trials, prior without that patient
z = pickle.load(open("results/short_search/r0_c2_PD21-L.pkl", "rb")); q = pickle.load(open("results/mab_response/r0_c2_PD21-L.pkl", "rb")); d = pickle.load(open("results/mab_response/twins/c2_PD21-L.pkl", "rb"))["twins"][q["halves"][0][q["learner"]]]
s = Search(exclude=["PD21-L"], noise=.11, seed=3000); b = Brain(d).session(3000); b.step(2000, d["reference"]); read = reader(b, d["reference"])
for _ in range(40): f, a = s.suggest(); s.add(f, a, read(f, a))
assert [k for k, _ in s.log] == [k for k, _ in z["trials"][4]][:40] and np.allclose([w for _, w in s.log], [w for _, w in z["trials"][4]][:40], atol=1e-6)
for k, w in z["trials"][4][40:]: u = np.zeros(26); u[[k, 25]] = 1; s.U += np.outer(u, u); s.v += u * w; s.log.append((k, w))
assert (s.best()["freq"], s.best()["amp"]) == z["pick"][4]
# 2. synthetic brains whose best setting is known: close to the optimum on average, better than the prior's favourite
Z = json.load(open(PRIOR)); rng = np.random.default_rng(0); lost, prior = [], []
for p in list(Z["reward"])[:5]:
    for t in range(0, 8, 2):
        true = np.array(Z["reward"][p][t]); s = Search(exclude=[p], seed=t)
        for _ in range(200): f, a = s.suggest(); k = s.index(f, a); w = true[k] + .11 * rng.standard_normal(); s.add(f, a, max(1., 33178 - (w - s.cost[k]) / .7 * (234149 - 33178)))
        g = s.best(); lost.append(true.max() - true[s.index(g["freq"], g["amp"])]); prior.append(true.max() - true[int(s.mu.argmax())])
assert np.mean(lost) < .6 * np.mean(prior), (np.mean(lost), np.mean(prior))
s = Search(); [s.add(130, 1000, p) for p in 1e5 + 8000 * rng.standard_normal(100)]; assert abs(s.noise - .0279) < .015, s.noise      # noise is learned
# 3. limits, units, bad input
s = Search(max_amp=1000, freqs=[130], seed=1); assert {s.suggest() for _ in range(200)} <= {(130, 0), (130, 250), (130, 500), (130, 1000)} and s.best()["amp"] <= 1000
x, y = Search(), Search(baseline=2.); x.add(130, 1000, .9 * Z["p_beta_off"]); y.add(130, 1000, 1.8); assert np.allclose(x.belief()[0], y.belief()[0])
for bad in ((131, 1000, 1.), (130, 1000, float("nan")), (130, 1000, 0.)):
    try: Search().add(*bad)
    except ValueError: continue
    raise AssertionError(bad)
with tempfile.TemporaryDirectory() as t:
    f = Path(t) / "l.csv"; f.write_text("freq,amp,p_beta\n"); run = lambda *a: subprocess.run([sys.executable, "find_setting.py", "--log", str(f), *a], capture_output=True, text=True)
    r = run("--baseline", "1", "--max-amp", "1000"); assert r.returncode == 0 and "try next" in r.stdout, r.stderr
    f.write_text("freq,amp,p_beta\n130,1000,.9\n,0,1.0\n180,500,.85\n"); r = run("--baseline", "1", "--max-amp", "1000"); assert "after 3 trials" in r.stdout, r.stderr; assert run("--baseline", "1").returncode and run("--max-amp", "1000").returncode
print("search ok", f"reward lost vs the true best {np.mean(lost):.4f}, prior's favourite {np.mean(prior):.4f}")
