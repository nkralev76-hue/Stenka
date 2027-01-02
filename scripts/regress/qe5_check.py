"""Search regression for the Qe5 blunder position.

Both evaluation modes must find a winning continuation at depths 5..10:
  - HCE  (UseNNUE false): must play d4e5 (Be5), the original HCE search gate.
  - NNUE (default, UseNNUE true): must play a winning continuation at every
    depth: e1e8 (Rxe8+ Qxe8, trading rooks into a won endgame), d4e5 (Be5)
    or e1f1. The v11.0 network chose e1e8 at all depths; the v12.0 network
    (Stockfish-19-distilled labels) chose d4e5 (e1f1 at depth 9); the v12.1
    network (more Stockfish-19-distilled positions) chooses d4e5 at depths
    5-6 and e1e8 at depths 7-10. All three score about +4.4 to +5.9 pawns in
    the engine's NNUE evaluation.

Usage: python scripts/regress/qe5_check.py [path-to-exe]
"""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXE = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "build" / "Stenka.exe")
FEN = "4r2k/pp4p1/7p/2Q5/q2B4/2P5/P4PPP/4R1K1 w - - 1 15"

# (label, setoption value or None for engine default, accepted winning bestmoves)
MODES = (
    ("default(NNUE)", None, ("e1e8", "d4e5", "e1f1")),
    ("NNUE(true)", "true", ("e1e8", "d4e5", "e1f1")),
    ("HCE(false)", "false", ("d4e5",)),
)

ok = True
for label, use_nnue, expected in MODES:
    for d in (5, 6, 7, 8, 9, 10):
        uci = "uci\n"
        if use_nnue is not None:
            uci += f"setoption name UseNNUE value {use_nnue}\n"
        uci += f"isready\nposition fen {FEN}\ngo depth {d}\nquit\n"
        out = subprocess.run([EXE], input=uci, text=True, capture_output=True, timeout=120).stdout
        best = None
        last_info = ""
        for line in out.splitlines():
            if line.startswith("info"):
                last_info = line
            if line.startswith("bestmove"):
                best = line.split()[1] if len(line.split()) > 1 else None
        good = best in expected
        if not good:
            ok = False
        exp = "/".join(expected)
        print(f"{'OK' if good else 'FAIL'}: {label} depth {d} bestmove {best} (expected {exp})  {last_info.split(' pv ')[0]}")
print("QE5 OK" if ok else "QE5 FAILED")
sys.exit(0 if ok else 1)
