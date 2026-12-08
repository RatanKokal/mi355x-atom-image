"""Usage: mark.py <phases.jsonl> <phase> <conc> start|end   -- append a monotonic_ns marker (start/end pairs are merged by the analyzer)."""
import sys, time, json
f, ph, c, which = sys.argv[1:5]
open(f, "a").write(json.dumps(dict(marker=which, phase=ph, conc=int(c), ns=time.monotonic_ns())) + "\n")
