# Scripts

## Build

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build.ps1
# optional: -Out build\Other.exe
```

Compiles `src\engine\*.cpp` with g++ (`-std=c++17 -O3 -march=native -static -fno-exceptions -DNDEBUG`)
into `build\Stenka.exe`.

## Regression suite

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\regress.ps1
# test an existing binary without rebuilding:
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\regress.ps1 -Exe build\Stenka.exe -SkipBuild
```

Runs:

1. `regress\perft_suite.py` — standard perft positions (counts must match exactly).
2. `regress\qe5_check.py` — the `Qe5??` position: HCE (`UseNNUE false`) must return `d4e5` (Be5) and NNUE/default must return `e1e8` (Rxe8+) at depth 5–10.
3. `regress\node_limit_check.py` — `go nodes 10000` must stop by itself and return a move.
4. `regress\selfplay_check.py` — two instances play short UCI games without crashing.
5. `regress\ponder_check.py` — real UCI pondering (`go ponder`, `ponderhit`, `stop`, immediate move after a long ponder).
6. `regress\keytest.cpp` — random do/undo games verify Zobrist `key`/`pawnKey` after every move
   (including promotion-heavy FENs).

## Matches

Matches are run with fastchess and temporary configs outside the repository, e.g.:

```powershell
tools\fastchess\fastchess-windows-x86-64\fastchess.exe -config file=<temp-config.json>
```

`config.json` and the existing match records are left untouched by the regression suite.
