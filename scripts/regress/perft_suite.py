"""Perft regression for Stenka.

Usage: python scripts/regress/perft_suite.py [path-to-exe]
"""
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXE = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "build" / "Stenka.exe")

CASES = [
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 5, 4865609),
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422333),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487),
    ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3894594),
    ("4r2k/pp4p1/7p/2Q5/q2B4/2P5/P4PPP/4R1K1 w - - 1 15", 4, None),
]


def run(fen, depth):
    uci = f"uci\nisready\nposition fen {fen}\nperft {depth}\nquit\n"
    out = subprocess.run([EXE], input=uci, text=True, capture_output=True, timeout=600).stdout
    for line in out.splitlines():
        if line.startswith("perft"):
            return line
    return "NO OUTPUT\n" + out


ok = True
for fen, d, expect in CASES:
    t = time.time()
    line = run(fen, d).strip()
    dt = time.time() - t
    got = -1
    if "=" in line:
        try:
            got = int(line.split("=")[1].strip().split()[0])
        except ValueError:
            got = -1
    status = "OK" if (expect is None or got == expect) else f"FAIL (expected {expect})"
    if expect is not None and got != expect:
        ok = False
    print(f"{status}: d{d} {got} in {dt:.1f}s  {fen[:50]}")
print("ALL PERFT OK" if ok else "PERFT FAILURES")
sys.exit(0 if ok else 1)
