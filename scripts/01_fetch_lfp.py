"""Stream OpenNeuro ds004998 FIF files over HTTP and keep only the STN-LFP channels.

The FIF files hold 306 MEG channels as well (174 GB in total). We parse the FIFF tag
stream as it arrives, keep the DBS-contact channels for the resting block and drop the
connection as soon as that block has ended.  Output: data/raw_lfp/<sub>_<task>_<med>.npz
"""
import csv, io, re, struct, sys, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

B = "https://s3.amazonaws.com/openneuro.org"
DS = "ds004998"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw_lfp"
MAX_REST = 300.0

def get(path):
    for k in range(4):
        try:
            return urllib.request.urlopen(f"{B}/{path}", timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code == 404: return None
        except Exception:
            pass
    raise IOError(path)

def ls(prefix):
    tok, out = "", []
    while True:
        u = f"{B}?list-type=2&prefix={urllib.parse.quote(prefix)}"
        if tok: u += "&continuation-token=" + urllib.parse.quote(tok, safe="")
        x = urllib.request.urlopen(u, timeout=60).read().decode()
        out += re.findall(r"<Key>(.*?)</Key>", x)
        m = re.search(r"<NextContinuationToken>(.*?)<", x)
        if not m: return out
        tok = m[1]

def tsv(path):
    b = get(path)
    return [] if b is None else list(csv.DictReader(io.StringIO(b.decode("utf-8-sig")), delimiter="\t"))

def stream(key, want, t_stop):
    """Return (sfreq, {name: signal in volts})."""
    r = urllib.request.urlopen(f"{B}/{key}", timeout=120)
    def rd(n):
        b = bytearray()
        while len(b) < n:
            c = r.read(min(n - len(b), 1 << 20))
            if not c: raise EOFError
            b += c
        return bytes(b)
    nchan = sf = None; chs = []; bufs = []; got = 0; sel = None
    dt = {4: ">f4", 3: ">i4", 2: ">i2", 16: ">i2"}
    try:
        while True:
            kind, typ, size, nxt = struct.unpack(">iIii", rd(16))
            d = rd(size)
            if nxt > 0: raise ValueError("non-sequential FIF")
            if kind == 200: nchan = struct.unpack(">i", d)[0]
            elif kind == 201: sf = struct.unpack(">f", d)[0]
            elif kind == 203:
                rng, cal = struct.unpack(">ff", d[12:20])
                chs.append((d[80:96].split(b"\0")[0].decode(), rng * cal))
            elif kind == 300:
                if sel is None:
                    chs = chs[:nchan]; names = [c[0] for c in chs]
                    sel = [names.index(w) for w in want if w in names]
                x = np.frombuffer(d, dt[typ & 0xFFFF]).reshape(-1, nchan)[:, sel].astype(np.float32)
                bufs.append(x); got += len(x)
                if got >= t_stop * sf: break
            elif kind == 301:
                raise ValueError("data skip")
    except EOFError:
        pass
    r.close()
    X = np.concatenate(bufs) * np.array([chs[i][1] for i in sel], np.float32)
    return sf, {chs[i][0]: X[:, j] for j, i in enumerate(sel)}

def job(a):
    sub, task, med, key = a
    out = OUT / f"{sub}_{task}_{med}.npz"
    if out.exists(): return f"have {out.name}"
    try:
        stem = re.sub(r"(_split-\d+)?_meg\.fif$", "", key)
        ev = tsv(stem + "_events.tsv") or tsv(re.sub(r"_meg\.fif$", "", key) + "_events.tsv")
        ch = tsv(stem + "_channels.tsv") or tsv(re.sub(r"_meg\.fif$", "", key) + "_channels.tsv")
        mont = tsv(f"{DS}/{sub}/ses-PeriOp/montage/{sub}_ses-PeriOp_montage.tsv")
        nm = {}
        for m in mont:
            nm[m["right_contacts_old"]] = m["right_contacts_new"]
            nm[m["left_contacts_old"]] = m["left_contacts_new"]
        nm = {k: v for k, v in nm.items() if k and k != "n/a"}
        rest = [(float(e["onset"]), float(e["duration"])) for e in ev if e["trial_type"].lower() == "rest"]
        bad = [(float(e["onset"]), float(e["duration"])) for e in ev if "bad" in e["trial_type"].lower()]
        if not rest or not nm: return f"SKIP {out.name}: rest={len(rest)} montage={len(nm)}"
        t0, dur = rest[0]; dur = min(dur, MAX_REST)
        sf, X = stream(key, list(nm), t0 + dur)
        status = {c["name"]: c.get("status", "good") for c in ch}
        names = list(X); a, b = int(t0 * sf), int((t0 + dur) * sf)
        np.savez_compressed(out, sf=sf, t0=t0, contacts=[nm[n] for n in names],
            good=[status.get(n, "good") == "good" for n in names],
            x_uV=np.stack([X[n][a:b] * 1e6 for n in names]).astype(np.float32), bad=np.array(bad), key=key)
        return f"ok {out.name} {(b-a)/sf:.0f}s ch={len(names)} good={sum(status.get(n)=='good' for n in names)}"
    except Exception as e:
        return f"FAIL {out.name}: {type(e).__name__} {e}"

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = {}
    for k in sorted(ls(DS + "/")):
        m = re.search(r"/(sub-\w+)_ses-PeriOp_task-(\w+?)_acq-(Med\w+?)_run-1(_split-01)?_meg\.fif$", k)
        if m: jobs[(m[1], m[2], m[3])] = k
    jobs = [(*a, k) for a, k in sorted(jobs.items(), key=lambda z: (not z[0][1].startswith(("Hold", "Rest")), z[0]))]
    print(len(jobs), "recordings", flush=True)
    with ThreadPoolExecutor(6) as ex:
        for s in ex.map(job, jobs): print(s, flush=True)
    print("DONE", flush=True)
