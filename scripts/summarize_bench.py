"""InferenceX-style summary of vllm bench serve results.
Usage: summarize_bench.py <results_dir> [<results_dir> ...]   (dirs contain c<N>.json)
tput_per_gpu = total_token_throughput / GPU_COUNT (1 here); interactivity = 1000 / TPOT_ms (as InferenceX's fixed_sequence.py)."""
import json, glob, os, re, sys
G = float(os.environ.get("GPU_COUNT", 1))
for d in sys.argv[1:]:
    rows = []
    for f in glob.glob(os.path.join(d, "c*.json")):
        c = int(re.search(r"c(\d+)\.json$", f).group(1)); r = json.load(open(f)); rows.append((c, r))
    print(f"\n== {d}")
    print("conc | prompts | total tok/s/GPU | out tok/s | intvty mean | intvty p99-TPOT | TTFT med ms | TTFT p99 ms | failed")
    for c, r in sorted(rows):
        g = lambda k: r.get(k)
        iv = lambda k: (1000 / r[k]) if r.get(k) else float("nan")
        print(f"{c:>4} | {r['num_prompts']:>7} | {r['total_token_throughput']/G:>14.0f} | {r['output_throughput']:>9.0f} | "
              f"{iv('mean_tpot_ms'):>11.1f} | {iv('p99_tpot_ms'):>15.1f} | {g('median_ttft_ms') or float('nan'):>11.0f} | {g('p99_ttft_ms') or float('nan'):>11.0f} | {r.get('failed')}")
