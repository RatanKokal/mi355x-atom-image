"""Convert a rocprofv3 kernel-trace CSV(.gz) into Chrome-trace JSON windows for ui.perfetto.dev.
usage: trace_to_perfetto.py <kt_kernel_trace.csv[.gz]> <phases.jsonl> <outdir>
Windows are picked from phases.jsonl; phase boundaries are drawn on their own track."""
import csv, gzip, json, sys, os

def cat(n):
    if n.startswith(('mfma_moe', 'gemm2_a4w4')) or 'MoeFlatmm' in n: return 'moe_gemm'
    if 'moe' in n.lower() or 'topkGating' in n: return 'moe_sort_route_quant'
    if 'attention' in n: return 'attention'
    if n.startswith('Cijk') or 'gemm' in n.lower() or 'wvSplitK' in n: return 'dense_gemm'
    return 'other'

def short(n):
    if n.startswith('mfma_moe1'): return 'moe1 ' + n.split('fp8_', 1)[-1][:28]
    if n.startswith('gemm2_a4w4'): return 'moe2 ' + n.replace('gemm2_a4w4_port_hmax8192_imax3072_', '')[:28]
    if 'MoeFlatmm' in n: return 'moe_ck_flatmm'
    if 'attention' in n: return 'unified_attention'
    return n[:60]

trace, phases_path, outdir = sys.argv[1:4]
ph = [json.loads(l) for l in open(phases_path)]
P = {(p['phase'], p['conc']): p for p in ph}
op = gzip.open if trace.endswith('.gz') else open

def rows():
    with op(trace, 'rt') as f:
        for r in csv.DictReader(f):
            yield int(r['Start_Timestamp']), int(r['End_Timestamp']), r

# window 1,3,4 straight from phase starts; window 2 needs the last hybrid attention call
def last_hybrid(p):
    t = None
    for a, b, r in rows():
        if p['start_ns'] <= a <= p['end_ns'] and r['Kernel_Name'] == '_unified_attention_gluon_kernel' \
           and int(r['Grid_Size_Y']) > 1000:
            t = a
    return t
e128 = P[('e2e', 128)]
th = last_hybrid(e128)
MS = 1_000_000
W = {
    'prefill_c64_2steps': (P[('prefill', 64)]['start_ns'], P[('prefill', 64)]['start_ns'] + 60 * MS),
    'hybrid_to_decode_c128': (th - 70 * MS, th + 30 * MS),
    'decode_c256_30ms': (P[('e2e', 256)]['start_ns'] + 30_000 * MS, P[('e2e', 256)]['start_ns'] + 30_030 * MS),
    'decode_c1_8ms': (P[('e2e', 1)]['start_ns'] + 1_000 * MS, P[('e2e', 1)]['start_ns'] + 1_008 * MS),
}
ev = {k: [] for k in W}
for a, b, r in rows():
    for k, (lo, hi) in W.items():
        if lo <= a < hi:
            n = r['Kernel_Name']
            ev[k].append({'name': short(n), 'cat': cat(n), 'ph': 'X', 'ts': (a - lo) / 1e3, 'dur': (b - a) / 1e3,
                          'pid': 1, 'tid': int(r['Queue_Id']) * 10 + int(r['Stream_Id']),
                          'args': {'kernel': n[:200], 'grid': [r['Grid_Size_X'], r['Grid_Size_Y'], r['Grid_Size_Z']],
                                   'wg': r['Workgroup_Size_X'], 'lds': r['LDS_Block_Size'],
                                   'vgpr': r['VGPR_Count'], 'agpr': r['Accum_VGPR_Count']}})
os.makedirs(outdir, exist_ok=True)
for k, (lo, hi) in W.items():
    meta = [{'name': 'process_name', 'ph': 'M', 'pid': 1, 'args': {'name': 'MI355X GPU kernels'}},
            {'name': 'process_name', 'ph': 'M', 'pid': 2, 'args': {'name': 'phases'}}]
    for p in ph:
        if p['end_ns'] > lo and p['start_ns'] < hi:
            meta.append({'name': f"{p['phase']} c={p['conc']}", 'cat': 'phase', 'ph': 'X', 'pid': 2, 'tid': 0,
                         'ts': max(p['start_ns'], lo) / 1e3 - lo / 1e3, 'dur': (min(p['end_ns'], hi) - max(p['start_ns'], lo)) / 1e3})
    path = os.path.join(outdir, k + '.json')
    json.dump({'traceEvents': meta + sorted(ev[k], key=lambda e: e['ts']), 'displayTimeUnit': 'ns'}, open(path, 'w'))
    print(f"{path}: {len(ev[k])} kernel events, window {(hi - lo) / 1e6:.0f} ms")
