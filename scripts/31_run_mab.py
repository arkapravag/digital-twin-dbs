"""Run the hierarchical MAB controller of `hierarchical-mab-for-dbs` (file untouched, its own default settings) on ensemble members, then score
what it chose on ALL members of the same patient.  usage: 31_run_mab.py CONTROLLER_DIR(final_code) [patients] [members] [out dir] [KEY=VALUE config overrides]"""
import sys, glob, pickle, time, os, io, contextlib, importlib.util, tempfile, functools, dataclasses, ast; from pathlib import Path; ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); from multiprocessing import get_context
import numpy as np
def learn(a):
    """One full controller run on one twin.  Returns the chosen setting and the whole history."""
    twin, cdir, seed, over = a; import matplotlib; matplotlib.use("Agg"); from pdtwin import fake_matlab as fm; e = fm.install(twin, mode=(twin[0] if isinstance(twin, list) else twin)["reference"], seed=seed)
    sp = importlib.util.spec_from_file_location("mab", Path(cdir) / "algorithm_random_then_greedy.py"); m = importlib.util.module_from_spec(sp); sys.modules["mab"] = m; sp.loader.exec_module(m); sys.path.insert(0, str(cdir)); import helpers
    if not hasattr(helpers.count_max_consecutive_zeros, "cache_info"): helpers.count_max_consecutive_zeros = functools.lru_cache(None)(helpers.count_max_consecutive_zeros)     # same values, computed once
    with tempfile.TemporaryDirectory(dir="/dev/shm") as d:
        old = os.getcwd(); os.chdir(d)
        try:
            cfg = dataclasses.replace(m.CONFIG, project_dir=str(cdir), output_dir=d + "/out", **over)
            with contextlib.redirect_stdout(io.StringIO()): r = m.run_single_mab_run(args=cfg, run_id=1, run_seed=seed, helpers=helpers, eng=e, parent_output_dir=Path(d) / "out")
            import pandas as pd; h = pd.read_csv(d + "/out/run_001/all_mab_raw_results.csv")[["phase", "freq", "curr", "pb", "rms", "reward"]]
        finally: os.chdir(old)
    return dict(meta={k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()}, phase=h["phase"].tolist(), hist=h[["freq", "curr", "pb", "rms", "reward"]].to_numpy(np.float32))
def pbm(a):
    from pdtwin.brain import Brain
    d, f, amp, seed, sec = a; return float(Brain(d).simulate([(3, None, f, amp), (sec, None, f, amp)], seed=seed)["p_beta"][3:].mean())
def cost(f, amp, H):
    """The controller's own reward terms that do not depend on the brain."""
    rms = amp * np.sqrt(30 / round(1e5 / f)) if amp else 0.; return -.1 * H.normalize_rms(rms) + .2 * H.normalize_consecutive_misses(H.count_max_consecutive_zeros(1000, int(f), int(amp)))
if __name__ == "__main__":
    cdir = Path(sys.argv[1]).resolve(); P = int(sys.argv[2]) if len(sys.argv) > 2 else 8; M = int(sys.argv[3]) if len(sys.argv) > 3 else 4; OUT = Path(sys.argv[4] if len(sys.argv) > 4 else ROOT / "results/mab"); OUT.mkdir(parents=True, exist_ok=True)
    over = {k: ast.literal_eval(v) for k, v in (x.split("=") for x in sys.argv[5:])}; sys.path.insert(0, str(cdir)); import helpers as H
    with get_context("spawn").Pool(4) as pool:
        for f in sorted(glob.glob(str(ROOT / "results/ensembles/*.pkl")))[:P]:
            g = OUT / Path(f).name
            if g.exists(): continue
            t0 = time.time(); z = pickle.load(open(f, "rb")); D = z["twins"]; L = pool.map(learn, [(D[i], str(cdir), 1000 + i, over) for i in range(M)], chunksize=1); t1 = time.time()
            A = [(L[i]["meta"]["best_square_freq"], L[i]["meta"]["best_square_curr"]) for i in range(M)] + [(130, 0), (130, 1000)]; ns, sec = 4, 20
            R = np.array(pool.map(pbm, [(d, *a, 8000 + s, sec) for a in A for d in D for s in range(ns)], chunksize=2)).reshape(len(A), len(D), ns)
            rew = np.array([[-.7 * H.normalize_pb_absolute(R[i, j].mean()) + cost(*A[i], H) for j in range(len(D))] for i in range(len(A))])
            nz = [(ff, aa) for ff in z["freqs"] for aa in z["amps"]]; K = np.array([[cost(*x, H) for x in nz]]); G = -.7 * (z["dose"].mean(-1).reshape(len(D), -1) - 33178) / (234149 - 33178) + K; own = [[A[i], nz[int(G[i].argmax())], (130, 1000), (130, 250), (130, 0)] for i in range(M)]
            O = np.array(pool.map(pbm, [(D[i], *a, 9000 + s, sec) for i in range(M) for a in own[i] for s in range(8)], chunksize=2)).reshape(M, 5, 8)      # own twin: controller, best of 24 grid settings, clinical, low dose, off
            pickle.dump(dict(own_arms=own, own_pb=O, own_reward=np.array([[-.7 * H.normalize_pb_absolute(O[i, j].mean()) + cost(*own[i][j], H) for j in range(5)] for i in range(M)]), id=z["id"], runs=L, arms=A, pb=R, reward=rew, overrides=over), open(g, "wb")); print(z["id"], A[:M], "reward gain over no DBS", (rew[:M] - rew[M]).mean(1).round(3), "clinical", (rew[-1] - rew[M]).mean().round(3), f"{t1-t0:.0f}+{time.time()-t1:.0f}s", flush=True)
    print("DONE")
