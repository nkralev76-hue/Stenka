"""UCI regression: `go nodes N` must stop by itself and return a move quickly.

Usage: python scripts/regress/node_limit_check.py [path-to-exe]
"""
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXE = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "build" / "Stenka.exe")

LIMIT = 10000
uci = f"uci\nisready\nposition startpos\ngo nodes {LIMIT}\nquit\n"
t = time.time()
out = subprocess.run([EXE], input=uci, text=True, capture_output=True, timeout=30).stdout
dt = time.time() - t
best = None
max_nodes = 0
for line in out.splitlines():
    if line.startswith("info") and " nodes " in line:
        parts = line.split()
        try:
            n = int(parts[parts.index("nodes") + 1])
            max_nodes = max(max_nodes, n)
        except (ValueError, IndexError):
            pass
    if line.startswith("bestmove"):
        best = line.split()[1] if len(line.split()) > 1 else None

ok = best is not None and best != "0000" and dt < 10 and max_nodes <= LIMIT + 2000
print(f"{'OK' if ok else 'FAIL'}: bestmove {best}, last nodes {max_nodes}, wall {dt:.2f}s (limit {LIMIT})")
print("NODE LIMIT OK" if ok else "NODE LIMIT FAILED")
sys.exit(0 if ok else 1)
