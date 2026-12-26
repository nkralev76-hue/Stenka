"""UCI ponder protocol regression for Stenka.

Checks that the engine:
  * prints a ponder move with bestmove,
  * keeps searching on `go ponder` and finishes normally after `ponderhit`,
  * stops promptly on `stop` during pondering,
  * can play immediately after a long ponder when its budget is already used.

Usage: python scripts/regress/ponder_check.py [path-to-exe]
"""
import pathlib
import queue
import subprocess
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXE = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "build" / "Stenka.exe")


class Engine:
    def __init__(self):
        self.p = subprocess.Popen(
            [EXE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        self.q = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        try:
            for line in self.p.stdout:
                self.q.put(line.rstrip("\r\n"))
        finally:
            self.q.put(None)

    def send(self, cmd):
        self.p.stdin.write(cmd + "\n")
        self.p.stdin.flush()

    def expect(self, prefix, timeout=8.0):
        end = time.monotonic() + timeout
        seen = []
        while True:
            left = end - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"timeout waiting for {prefix}; last lines: {seen[-3:]}")
            try:
                line = self.q.get(timeout=left)
            except queue.Empty:
                raise TimeoutError(f"timeout waiting for {prefix}; last lines: {seen[-3:]}")
            if line is None:
                raise RuntimeError(f"engine exited while waiting for {prefix}; last lines: {seen[-3:]}")
            seen.append(line)
            if line.startswith(prefix):
                return line, seen

    def close(self):
        try:
            self.send("quit")
        except Exception:
            pass
        try:
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()
            self.p.wait()
        self.reader.join(timeout=2)
        for stream in (self.p.stdin, self.p.stdout):
            try:
                stream.close()
            except Exception:
                pass


def parse_bestmove(line):
    parts = line.split()
    best = parts[1] if len(parts) > 1 else None
    ponder = parts[3] if len(parts) >= 4 and parts[2] == "ponder" else None
    return best, ponder


def main():
    e = Engine()
    ok = True
    try:
        e.send("uci")
        e.expect("uciok")
        e.send("isready")
        e.expect("readyok")

        # 1. Normal search must return bestmove plus a ponder move.
        e.send("position startpos")
        e.send("go wtime 4000 btime 4000 winc 50 binc 50")
        line, _ = e.expect("bestmove", 8)
        best, ponder = parse_bestmove(line)
        good = best is not None and ponder is not None
        ok = ok and good
        print(f"{'OK' if good else 'FAIL'}: bestmove {best} ponder {ponder}")
        if not ponder:
            raise RuntimeError("no ponder move in normal search")

        pos = f"position startpos moves {best} {ponder}"

        # 2. Ponderhit after a short wait: continue timed search and answer.
        e.send(pos)
        e.send("go ponder wtime 4000 btime 4000 winc 50 binc 50")
        time.sleep(0.05)
        e.send("ponderhit")
        line, _ = e.expect("bestmove", 8)
        print(f"OK: ponderhit after short ponder -> {line}")

        # 3. Long ponder (opponent used more than our move budget): after
        #    ponderhit the engine should play almost immediately.
        e.send(pos)
        e.send("go ponder wtime 10000 btime 10000 winc 0 binc 0")
        time.sleep(0.55)
        t0 = time.monotonic()
        e.send("ponderhit")
        line, _ = e.expect("bestmove", 8)
        dt = time.monotonic() - t0
        good = dt < 0.5
        ok = ok and good
        print(f"{'OK' if good else 'FAIL'}: long ponder -> {line} ({dt:.3f}s after ponderhit)")

        # 4. Wrong prediction: stop during ponder, then run a new search.
        e.send(pos)
        e.send("go ponder wtime 4000 btime 4000 winc 50 binc 50")
        time.sleep(0.1)
        e.send("stop")
        line, _ = e.expect("bestmove", 5)
        print(f"OK: stop during ponder -> {line}")
        e.send("position startpos moves e2e4")
        e.send("go wtime 4000 btime 4000 winc 50 binc 50")
        line, _ = e.expect("bestmove", 8)
        print(f"OK: search after stop -> {line}")

        # 5. Immediate ponderhit (no waiting): must not hang.
        e.send(pos)
        e.send("go ponder wtime 2000 btime 2000 winc 0 binc 0")
        e.send("ponderhit")
        line, _ = e.expect("bestmove", 8)
        print(f"OK: immediate ponderhit -> {line}")

        e.send("isready")
        e.expect("readyok")
    except Exception as exc:
        ok = False
        print(f"FAIL: {exc}")
    finally:
        e.close()
    print("PONDER OK" if ok else "PONDER FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
