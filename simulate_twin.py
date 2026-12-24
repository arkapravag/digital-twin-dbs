#!/usr/bin/env python3
"""Run a twin through a schedule of modes and DBS settings.

  python3 simulate_twin.py P01.json "60:off_rest, 60:off_rest@130/1000, 60:on_rest, 30:on_rest+off_walk, 30:off_rest+0.5*on_rest" --out run1

Each item is SECONDS:MODE[@FREQ_HZ/AMP].  Modes add up with + and scale with a number, e.g. 0.5*on_rest = half-way to ON.
Writes run1.csv (one row per second), run1.npz (1 kHz GPi/STN/GPe voltage, beta-band LFP in the patient's units) and run1.png.
"""
import argparse, sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from pdtwin.brain import Brain
def parse(s, ref):
    out = []
    for it in filter(None, map(str.strip, s.split(","))):
        try:
            sec, rest = it.split(":", 1); rest, _, st = rest.partition("@"); w = {}
            for p in rest.split("+"):
                a, _, b = p.strip().rpartition("*"); w[b.strip()] = w.get(b.strip(), 0) + (float(a) if a else 1.)
            f, a = map(float, st.split("/")) if st else (0., 0.); out.append(dict(seconds=float(sec), mode=w, freq=f, amp=a, label=it.split(":", 1)[1].strip()))
        except ValueError: sys.exit(f"cannot read {it!r}; expected SECONDS:MODE[@FREQ/AMP]")
        if out[-1]["seconds"] < 1: sys.exit(f"{it!r}: at least 1 second")
    return out
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("twin"); ap.add_argument("schedule"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--no-drift", action="store_true"); ap.add_argument("--out", default="run"); a = ap.parse_args()
    if not Path(a.twin).exists(): sys.exit(f"{a.twin}: no such file")
    b = Brain.load(a.twin); S = parse(a.schedule, b.d["reference"])
    for q in S:
        for k in q["mode"]:
            if k not in b.modes: sys.exit(f"unknown mode {k!r}; this twin has: {', '.join(b.modes)}")
    o = b.simulate(S, seed=a.seed, drift=not a.no_drift); lab = [q["label"] for q in S for _ in range(int(round(q["seconds"])))]
    with open(a.out + ".csv", "w") as f:
        f.write("t_s,condition,freq_hz,amp_uA_cm2,p_beta,p_beta_rel_healthy,rate_stn_hz,rate_gpi_hz\n")
        for i in range(len(lab)): f.write(f"{o['t'][i]:.0f},{lab[i]},{o['freq'][i]:g},{o['amp'][i]:g},{o['p_beta'][i]:.0f},{o['p_beta_rel'][i]:.3f},{o['rates_hz'][i]['STN']:.1f},{o['rates_hz'][i]['GPi']:.1f}\n")
    np.savez_compressed(a.out + ".npz", fs=1000, vgi=o["vgi"], vsn=o["vsn"], vge=o["vge"], lfp=b.lfp(o["vgi"]))
    n = 0
    for q in S: k = int(round(q["seconds"])); print(f"{q['label']:36s} p_beta/healthy {o['p_beta_rel'][n:n+k].mean():.2f}"); n += k
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 3), layout="constrained"); ax.plot(o["t"], o["p_beta_rel"], color="#2a78d6", lw=1); n = 0
    for i, q in enumerate(S): k = int(round(q["seconds"])); ax.axvspan(n, n + k, color="#888", alpha=.12 if i % 2 else 0, lw=0); ax.plot([n, n + k], [o["p_beta_rel"][n:n + k].mean()] * 2, color="#222", lw=2); ax.text(n + k / 2, 1.01, q["label"], transform=ax.get_xaxis_transform(), ha="center", fontsize=7); n += k
    ax.spines[["top", "right"]].set_visible(False); ax.set(xlabel="time (s)", ylabel="p_beta / healthy", xlim=(0, n)); fig.savefig(a.out + ".png", dpi=170); print(f"wrote {a.out}.csv, .npz, .png")
