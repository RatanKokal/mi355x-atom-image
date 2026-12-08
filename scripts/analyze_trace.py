"""Usage: analyze_trace.py <trace.csv | dir containing *kernel_trace.csv> phases.jsonl out.json
Streams (chunked, numpy) one or more rocprofv3 kernel traces of any size and reports, per logged phase window:
top-15 kernels by GPU time, GPU busy (sum of kernel durations), union-busy and idle gaps, plus static per-kernel launch info
(grid/workgroup/VGPR/LDS/scratch where the trace has those columns).
phases.jsonl lines are either full records {phase,conc,start_ns,end_ns} or markers {marker:start|end,phase,conc,ns} (merged).
Window mapping ("method" in output): "clock" = logged time.monotonic_ns() windows if every window contains kernels,
else "gaps" = idle gaps >= GAP_S matched from the end (only meaningful for isolated phases with idle gaps between them).
Each isolated 'e2e' phase is also cut into e2e_prefill / e2e_decode using the measured prefill-only duration.
Exits non-zero if no consistent mapping exists instead of emitting wrong numbers."""
import json, sys, os, glob, collections
import numpy as np, pandas as pd
trace, phases_f, out = sys.argv[1:4]
GAP_S = float(os.environ.get("GAP_S", 3.0))
files = sorted(glob.glob(os.path.join(trace, "**", "*kernel_trace.csv"), recursive=True)) if os.path.isdir(trace) else [trace]
if not files: sys.exit(f"ERROR: no *kernel_trace.csv under {trace}")

# ---- phases (full records or start/end markers)
phases, open_m = [], {}
for l in open(phases_f):
    if not l.strip(): continue
    r = json.loads(l)
    if "marker" in r:
        k = (r["phase"], r["conc"])
        if r["marker"] == "start": open_m[k] = r["ns"]
        elif k in open_m: phases.append(dict(phase=r["phase"], conc=r["conc"], start_ns=open_m.pop(k), end_ns=r["ns"]))
    else: phases.append(r)
if not phases: sys.exit("ERROR: no phases in " + phases_f)

# ---- stream traces
STATIC = ["Grid_Size_X", "Grid_Size_Y", "Grid_Size_Z", "Workgroup_Size_X", "Workgroup_Size_Y", "Workgroup_Size_Z",
          "LDS_Block_Size", "Scratch_Size", "VGPR_Count", "Accum_VGPR_Count", "SGPR_Count"]
names, nid, static = [], {}, {}
S, E, I = [], [], []
for f in files:
    hdr = pd.read_csv(f, nrows=0).columns
    use = [c for c in ["Kernel_Name", "Start_Timestamp", "End_Timestamp"] + STATIC if c in hdr]
    for ch in pd.read_csv(f, usecols=use, chunksize=2_000_000):
        codes, uniq = pd.factorize(ch["Kernel_Name"].str.slice(0, 160))
        g = np.empty(len(uniq), dtype=np.int64)
        for j, n in enumerate(uniq):
            if n not in nid:
                nid[n] = len(names); names.append(n)
                row = ch.iloc[int(np.argmax(codes == j))]
                static[nid[n]] = {c: (int(row[c]) if str(row[c]).lstrip("-").isdigit() else row[c]) for c in STATIC if c in ch.columns}
            g[j] = nid[n]
        S.append(ch["Start_Timestamp"].to_numpy(np.int64)); E.append(ch["End_Timestamp"].to_numpy(np.int64)); I.append(g[codes])
    print(f"read {f}", flush=True)
S, E, I = np.concatenate(S), np.concatenate(E), np.concatenate(I)
o = np.argsort(S, kind="stable"); S, E, I = S[o], E[o], I[o]
print(f"{len(S)} kernels, {len(names)} distinct, {len(files)} file(s)")

def count_in(s, e): return int(np.searchsorted(S, e, "right") - np.searchsorted(S, s, "left"))
windows, method = None, None
if all(count_in(p["start_ns"], p["end_ns"]) > 0 for p in phases):
    windows, method = [(p["start_ns"], p["end_ns"]) for p in phases], "clock"
else:
    cm = np.maximum.accumulate(E); brk = np.where(S[1:] - cm[:-1] > GAP_S * 1e9)[0]
    st = np.concatenate(([0], brk + 1)); en = np.concatenate((brk, [len(S) - 1]))
    segs = [(int(S[a]), int(cm[b])) for a, b in zip(st, en)]
    print(f"{len(segs)} busy segments by gaps >= {GAP_S}s, {len(phases)} phases expected")
    if len(segs) >= len(phases): windows, method = segs[-len(phases):], "gaps"
if windows is None: sys.exit("ERROR: no consistent phase mapping (no kernels in logged windows and gap count too low)")
print("window mapping method:", method)

items = [(p["phase"], p["conc"], w) for p, w in zip(phases, windows)]
pf = {c: w for ph, c, w in items if ph == "prefill"}
for ph, c, (s, e) in list(items):
    if ph == "e2e" and c in pf:
        d = pf[c][1] - pf[c][0]; cut = s + int(1.1 * d); tail = e - int(0.05 * (e - s))
        items.append(("e2e_prefill", c, (s, cut)))
        if tail > cut: items.append(("e2e_decode", c, (cut, tail)))

res = []
for ph, c, (s, e) in items:
    lo, hi = int(np.searchsorted(S, s, "left")), int(np.searchsorted(S, e, "right"))
    ws, we, wi = S[lo:hi], E[lo:hi], I[lo:hi]
    if len(ws) == 0: res.append(dict(phase=ph, conc=c, method=method, wall_ms=(e - s) / 1e6, kernels=0, gpu_busy_ms=0, top=[])); continue
    dur = we - ws; tot = int(dur.sum())
    cm = np.maximum.accumulate(we); idle = int(np.maximum(0, ws[1:] - cm[:-1]).sum()) + max(0, int(ws[0]) - s) + max(0, e - int(cm[-1]))
    cnt = np.bincount(wi, minlength=len(names)); tm = np.bincount(wi, weights=dur, minlength=len(names))
    top = np.argsort(-tm)[:15]
    res.append(dict(phase=ph, conc=c, method=method, wall_ms=(e - s) / 1e6, kernels=hi - lo, gpu_busy_ms=tot / 1e6,
        gpu_idle_ms=idle / 1e6, gpu_idle_pct=100 * idle / max(e - s, 1),
        top=[dict(name=names[i], count=int(cnt[i]), total_ms=float(tm[i]) / 1e6, avg_us=float(tm[i]) / cnt[i] / 1e3,
                  pct=100 * float(tm[i]) / max(tot, 1), launch=static.get(int(i), {})) for i in top]))
json.dump(res, open(out, "w"), indent=1)
print("wrote", out, len(res), "entries")
