"""Usage: kernel_breakdown.py <run_dir> -> prints (and writes <run_dir>/kernel_breakdown.md) category shares and top kernels
per config/phase/concurrency from profiles/<arm>_isolated/summary.json (top-15 kernels per phase; remainder shown as 'unlisted')."""
import json, re, sys
import os
run=sys.argv[1]; CFGS=tuple(os.environ.get("ARMS","noatom atom_vllm atom").split()); CONCS=(1,4,8,16,32,64,128,256)
S={c:json.load(open(f"{run}/profiles/{c}_isolated/summary.json")) for c in CFGS}
def cat(n):
    if re.search(r"mxfp4|moe|Moe|gemm2_a4w4|MoeFlatmm", n) and "sorting" not in n.lower() and "indexFunc" not in n: return "MoE GEMMs"
    if "attention" in n.lower(): return "Attention"
    if re.search(r"Cijk_|wvSplitK|_gemm_a16_w16|hipblas|gemm_", n): return "Dense GEMMs"
    if re.search(r"sorting|topk|indexFunc|index_put|gather|scatter", n, re.I): return "Routing/sort/index"
    return "Elementwise/norm/rope/copy/other"
CATS=["MoE GEMMs","Attention","Dense GEMMs","Routing/sort/index","Elementwise/norm/rope/copy/other"]
def get(cfg,ph,c): return next(s for s in S[cfg] if s['phase']==ph and s['conc']==c)
def short(n): n=re.sub(r"\(.*","",n); n=re.sub(r"^void ","",n); return (n[:64]+"..") if len(n)>66 else n
out=[]
def P(s=""): out.append(s); print(s)
P(f"# Kernel time breakdown (share of GPU kernel time in window; top-15 kernels per window)\n")
for ph,label in (("prefill","PREFILL-ONLY phase (8192 in / 1 out)"),("e2e_decode","DECODE plateau window (8192 ctx, 1024 out)")):
    for cfg in CFGS:
        P(f"\n## {label} - {cfg}\n")
        P("| conc | "+" | ".join(CATS)+" | unlisted (<top15) | window wall ms |"); P("|"+"---|"*(len(CATS)+3))
        for c in CONCS:
            s=get(cfg,ph,c); sh={k:0.0 for k in CATS}
            for k in s['top']: sh[cat(k['name'])]+=k['pct']
            unl=max(0.0,100-sum(sh.values()))
            P(f"| {c} | "+" | ".join(f"{sh[k]:.1f}%" for k in CATS)+f" | {unl:.1f}% | {s['wall_ms']:.0f} |")
for ph,label in (("prefill","PREFILL"),("e2e_decode","DECODE")):
    for cfg in CFGS:
        P(f"\n## Top-3 individual kernels - {label} - {cfg}  (share, avg us/call, name)\n")
        for c in CONCS:
            t=get(cfg,ph,c)['top'][:3]
            P(f"- c={c}: "+" ; ".join(f"{k['pct']:.0f}% {k['avg_us']:.0f}us {short(k['name'])}" for k in t))
open(f"{run}/kernel_breakdown.md","w").write("\n".join(out)+"\n")
