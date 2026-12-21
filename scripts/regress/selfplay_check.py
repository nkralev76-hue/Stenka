"""Smoke regression: two engine instances play a short game over UCI without crashing.

Usage: python scripts/regress/selfplay_check.py [path-to-exe]
"""
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXE = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "build" / "Stenka.exe")
MAX_PLIES = 30
DEPTH = 4


class Engine:
    def __init__(self):
        self.p = subprocess.Popen([EXE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.send("uci")
        self.wait_for("uciok")
        self.send("isready")
        self.wait_for("readyok")

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def wait_for(self, token, timeout_lines=500):
        for _ in range(timeout_lines):
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("engine exited unexpectedly")
            if line.strip().startswith(token):
                return line.strip()
        raise RuntimeError(f"timeout waiting for {token}")

    def bestmove(self, moves):
        pos = "position startpos" + (" moves " + " ".join(moves) if moves else "")
        self.send(pos)
        self.send(f"go depth {DEPTH}")
        line = self.wait_for("bestmove")
        parts = line.split()
        return parts[1] if len(parts) > 1 else None

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


ok = True
for game in range(2):
    engines = [Engine(), Engine()]
    moves = []
    try:
        for ply in range(MAX_PLIES):
            mv = engines[ply % 2].bestmove(moves)
            if not mv or mv == "0000":
                break
            if len(mv) not in (4, 5):
                raise RuntimeError(f"bad bestmove: {mv!r}")
            moves.append(mv)
        print(f"game {game + 1}: {len(moves)} plies played cleanly")
    except Exception as e:
        ok = False
        print(f"game {game + 1}: FAIL {e}")
    finally:
        for eng in engines:
            eng.close()

print("SELFPLAY OK" if ok else "SELFPLAY FAILED")
sys.exit(0 if ok else 1)
