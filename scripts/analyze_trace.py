"""Usage: analyze_trace.py kernel_trace.csv phases.jsonl out.json
Split one rocprofv3 kernel trace into per-phase windows and report top kernels by GPU time.
Window mapping (reported in the output as "method"):
  1. "clock": logged time.monotonic_ns() windows, used only if every phase contains kernels.
  2. "gaps":  idle gaps (>= GAP_S, default 3s) in the kernel timeline matched, in order from the end, to the phases.
Each concurrency's e2e phase is also cut into e2e_prefill / e2e_decode using the measured prefill-only duration.
Exits non-zero if no consistent mapping exists, rather than emitting wrong numbers."""
import csv, json, sys, os, bisect, collections
trace, phases_f, out = sys.argv[1:4]
GAP_S = float(os.environ.get("GAP_S", 3.0))
phases = [json.loads(l) for l in open(phases_f)]

names, nid, rows = [], {}, []
for r in csv.DictReader(open(trace)):
    n = r["Kernel_Name"][:160]
    if n not in nid: nid[n] = len(names); names.append(n)
    rows.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), nid[n]))
rows.sort(); starts = [r[0] for r in rows]
print(f"{len(rows)} kernels, {len(names)} distinct")

def count_in(s, e): return bisect.bisect_right(starts, e) - bisect.bisect_left(starts, s)

windows, method = None, None
if all(count_in(p["start_ns"], p["end_ns"]) > 0 for p in phases):
    windows, method = [(p["start_ns"], p["end_ns"]) for p in phases], "clock"
else:
    segs, cs, ce = [], None, None
    for s, e, _ in rows:
        if cs is None: cs, ce = s, e
        elif s - ce > GAP_S * 1e9: segs.append((cs, ce)); cs, ce = s, e
        else: ce = max(ce, e)
    if cs is not None: segs.append((cs, ce))
    print(f"{len(segs)} busy segments found by gaps >= {GAP_S}s, {len(phases)} phases expected")
    if len(segs) >= len(phases):
        windows, method = segs[-len(phases):], "gaps"
if windows is None:
    sys.exit("ERROR: no consistent phase mapping (no kernels in logged windows and gap count too low)")
print("window mapping method:", method)

# derived windows: split each e2e phase using that concurrency's prefill-only duration (in trace clock)
items = [(p["phase"], p["conc"], w) for p, w in zip(phases, windows)]
pf = {c: w for ph, c, w in items if ph == "prefill"}
for ph, c, (s, e) in list(items):
    if ph == "e2e" and c in pf:
        d = pf[c][1] - pf[c][0]; cut = s + int(1.1 * d); tail = e - int(0.05 * (e - s))
        items.append(("e2e_prefill", c, (s, cut)))
        if tail > cut: items.append(("e2e_decode", c, (cut, tail)))

res = []
for ph, c, (s, e) in items:
    lo, hi = bisect.bisect_left(starts, s), bisect.bisect_right(starts, e)
    agg = collections.defaultdict(lambda: [0, 0]); tot = 0
    for st, en, i in rows[lo:hi]:
        a = agg[i]; a[0] += 1; a[1] += en - st; tot += en - st
    top = sorted(agg.items(), key=lambda kv: -kv[1][1])[:15]
    res.append(dict(phase=ph, conc=c, method=method, wall_ms=(e - s) / 1e6, kernels=hi - lo, gpu_busy_ms=tot / 1e6,
        top=[dict(name=names[i], count=v[0], total_ms=v[1] / 1e6, avg_us=v[1] / v[0] / 1e3, pct=100 * v[1] / max(tot, 1)) for i, v in top]))
json.dump(res, open(out, "w"), indent=1)
print("wrote", out, len(res), "entries")
