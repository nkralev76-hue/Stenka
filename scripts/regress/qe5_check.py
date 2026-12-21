"""Search regression: in the Qe5 blunder position Stenka must find Bxe5 (d4e5).

Usage: python scripts/regress/qe5_check.py [path-to-exe]
"""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXE = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "build" / "Stenka.exe")
FEN = "4r2k/pp4p1/7p/2Q5/q2B4/2P5/P4PPP/4R1K1 w - - 1 15"
EXPECTED = "d4e5"

ok = True
for d in (5, 6, 7, 8, 9, 10):
    uci = f"uci\nisready\nposition fen {FEN}\ngo depth {d}\nquit\n"
    out = subprocess.run([EXE], input=uci, text=True, capture_output=True, timeout=120).stdout
    best = None
    last_info = ""
    for line in out.splitlines():
        if line.startswith("info"):
            last_info = line
        if line.startswith("bestmove"):
            best = line.split()[1] if len(line.split()) > 1 else None
    good = best == EXPECTED
    if not good:
        ok = False
    print(f"{'OK' if good else 'FAIL'}: depth {d} bestmove {best} (expected {EXPECTED})  {last_info.split(' pv ')[0]}")
print("QE5 OK" if ok else "QE5 FAILED")
sys.exit(0 if ok else 1)
