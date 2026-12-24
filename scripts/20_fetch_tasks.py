"""Add the task blocks (HoldL/R = static forearm extension, MoveL/R = self-paced fist-clenching) of ds004998 to the resting LFP.
Seeks straight to the task blocks with HTTP ranges and keeps up to 180 s.  Output: data/raw_task/*.npz (same format)."""
import sys, importlib.util, struct, urllib.request, re, glob; from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
R = Path(__file__).resolve().parents[1]; s = importlib.util.spec_from_file_location("f", R / "scripts/01_fetch_lfp.py"); F = importlib.util.module_from_spec(s); s.loader.exec_module(F)
OUT = R / "data/raw_task"; MAXT = 180.
def rng(key, a, b):
    for k in range(5):
        try: return urllib.request.urlopen(urllib.request.Request(f"{F.B}/{key}", headers={"Range": f"bytes={a}-{b-1}"}), timeout=120).read()
        except Exception as e: err = e
    raise err
def job(p):
    out = OUT / Path(p).name
    if out.exists(): return "have " + out.name
    try:
        d0 = np.load(p, allow_pickle=True); key = str(d0["key"]); stem = re.sub(r"(_split-\d+)?_meg\.fif$", "", key)
        ev = F.tsv(stem + "_events.tsv") or F.tsv(re.sub(r"_meg\.fif$", "", key) + "_events.tsv")
        E = sorted((float(e["onset"]), float(e["duration"])) for e in ev if re.match(r"(Hold|Move)[LR]", e["trial_type"]))
        if not E: return "SKIP no task " + out.name
        head = rng(key, 0, 16_000_000); pos = 0; chs = []; nchan = sf = first = None
        while first is None:
            kind, typ, size, nxt = struct.unpack(">iIii", head[pos:pos + 16]); d = head[pos + 16:pos + 16 + size]
            if kind == 200: nchan = struct.unpack(">i", d)[0]
            elif kind == 201: sf = struct.unpack(">f", d)[0]
            elif kind == 203: a, c = struct.unpack(">ff", d[12:20]); chs.append((d[80:96].split(b"\0")[0].decode(), a * c))
            elif kind == 300: first, bs, dt = pos, size, {4: ">f4", 3: ">i4", 2: ">i2", 16: ">i2"}[typ & 0xFFFF]
            pos += 16 + size
        chs = chs[:nchan]; mont = F.tsv(f"{F.DS}/{Path(p).name.split('_')[0]}/ses-PeriOp/montage/{Path(p).name.split('_')[0]}_ses-PeriOp_montage.tsv")
        nm = {m[f"{q}_contacts_new"]: m[f"{q}_contacts_old"] for m in mont for q in ("left", "right")}; con = list(map(str, d0["contacts"]))
        sel = [[c[0] for c in chs].index(nm[c]) for c in con]; cal = np.array([chs[i][1] for i in sel])
        ns = bs // (nchan * np.dtype(dt).itemsize); B = bs + 16; tot = 0; X = []; seg = []; hz = float(sf)
        for on, du in E:
            du = min(du, MAXT - tot)
            if du < 5: break
            i0, i1 = int(on * hz) // ns, int((on + du) * hz) // ns; parts = []
            for i in range(i0, i1, 40):
                j = min(i1, i + 40); b = rng(key, first + i * B, first + j * B)
                for k in range(len(b) // B):
                    if struct.unpack(">i", b[k * B:k * B + 4])[0] != 300: raise EOFError
                    parts.append(np.frombuffer(b[k * B + 16:(k + 1) * B], dt).reshape(-1, nchan)[:, sel].astype(np.float32))
                if len(b) < (j - i) * B: break
            if not parts: break
            x = np.concatenate(parts) * cal * 1e6; X.append(x.T.astype(np.float32)); seg.append((i0 * ns / hz, x.shape[0] / hz)); tot += x.shape[0] / hz
        bad = np.array([(float(e["onset"]), float(e["duration"])) for e in ev if "bad" in e["trial_type"].lower()])
        np.savez_compressed(out, sf=hz, contacts=d0["contacts"], good=d0["good"], seg=np.array(seg), bad=bad, x_uV=np.concatenate(X, 1), key=key)
        return f"ok {out.name} {tot:.0f}s blocks={len(seg)}"
    except Exception as e: return f"FAIL {Path(p).name}: {type(e).__name__} {e}"
if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); J = sorted(glob.glob(str(R / "data/raw_lfp/*.npz"))); J = J[:int(sys.argv[1])] if len(sys.argv) > 1 else J
    with ThreadPoolExecutor(8) as ex:
        for r in ex.map(job, J): print(r, flush=True)
    print("DONE")
