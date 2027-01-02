# Stenka

Stenka is a UCI chess engine written in C++17 with a hand-crafted evaluation (HCE) and a multi-threaded alpha-beta search.

- **Author:** Nikolay Kralev
- **License:** GNU General Public License v3.0 or later (see [LICENSE](LICENSE))

## Download

Prebuilt Windows x86-64 binaries (portable and native) are available in [Releases](https://github.com/nkralev76-hue/Stenka/releases/latest). Source archives for every release are attached to the same release page.

## Features

- Bitboard position representation with magic-bitboard sliding attacks
- Hand-crafted tapered evaluation: material and piece-square tables, pawn structure, mobility, king safety, threats and passed pawns
- NNUE evaluation (enabled by default; disable with `UseNNUE false`): embedded 768→256 residual network (SCReLU hidden layer, incremental int16 accumulator with AVX2 fast path, quantized output) trained on ~20.8M positions, refining the HCE score; `NNUEFile` can also load external SNC networks with a 512-neuron hidden layer
- Principal Variation Search (PVS) with aspiration windows
- Transposition table with Zobrist hashing and prefetch
- Null-move pruning, ProbCut and internal iterative reduction
- Late move reductions with correction history and singular extensions
- Capture, continuation and correction history heuristics
- Late move pruning, futility pruning, SEE pruning and delta pruning in quiescence search
- Multi-threaded search (lazy SMP, up to 16 threads, default 3)
- Real UCI pondering: searches on the opponent's time, resumes as a timed search on `ponderhit`, and moves immediately when the opponent's think time already exceeded the move budget
- Low-latency time management with configurable move overhead

## Strength

Measured in 400-, 800- and 1600-game matches at 1s + 0.01s increment, 6 concurrent games, Hash 16 MB, Threads 3, using the UHO_4060_v2 opening book:

| Match | Score | W / D / L | Elo |
|-------|-------|-----------|-----|
| Stenka v8 vs Sonnet 5.5 (HCE) | 77.38% | +246 =127 -27 | +213.60 ± 28.81 |
| Stenka v8 vs Stenka v4 | 61.75% | +175 =144 -81 | +83.20 ± 26.41 |
| Stenka v8.1 + NNUE residual (`UseNNUE true`) vs Stenka v8.1 (HCE) | 63.38% | +205 =97 -98 | +95.26 ± 30.50 |
| Stenka v10.0 + NNUE (`UseNNUE true`) vs Stenka v8.1 (HCE) | 71.88% | +489 =172 -139 | +162.99 ± 21.97 |
| Stenka v10.0 + NNUE (`UseNNUE true`) vs Stenka v9.0 (NNUE pilot) | 55.56% | +312 =265 -223 | +38.81 ± 18.49 |
| Stenka v11.0 vs Stenka v10.1 (embedded binaries, 800 games) | 56.25% | +313 =274 -213 | +43.66 ± 18.0 |
| Stenka v11.0 network vs v10.1 network (same binary, 1600 games) | 53.97% | +575 =577 -448 | +27.64 ± 13.10 |
| Stenka v12.0 network vs v11.0 network (same binary, 800 games) | 58.12% | +344 =242 -214 | +56.96 ± 19.45 |
| Stenka v12.0 network vs v11.0 network (same binary, 1600 games) | 53.41% | +583 =543 -474 | +23.71 ± 13.19 |
| Stenka v12.0 network vs v11.0 network (same binary, 2400 games combined) | 54.98% | +927 =785 -688 | ~+34.7 |
| Stenka v12.1 network vs v12.0 network (same binary, 800 games) | 54.31% | +300 =269 -231 | +30.04 ± 18.55 |
| Stenka v12.1 network vs v12.0 network (same binary, 1600 games) | 50.94% | +553 =524 -523 | +6.52 ± 13.70 |
| Stenka v12.1 network vs v12.0 network (same binary, 2400 games combined) | 52.06% | +853 =793 -754 | ~+14.3 |
| Stenka v12.1 vs Stenka v12.0 (embedded binaries, 800 games) | 61.50% | +371 =242 -187 | +81.37 ± 19.78 |

### Network training data

The v12.1 embedded network was trained on 20.80M positions after the `|score| < 1900` filter: the 14.79M self-play positions of the v10/v11 generations (teachers: Stenka's own HCE and NNUE search), 3.00M generation-4 positions taken from Stenka v11.0 self-play games, and 3.00M generation-5 positions taken from Stenka v12.0 self-play games. All 6.00M generation-4/5 labels are **Stockfish 19** search evaluations of the exact positions (`go nodes 1000`, score scaled by 0.83 to the Stenka centipawn scale); the game moves, HCE column, trainer and all network weights are the project's own. No third-party network weights or evaluation tables are used. (v12.0 used the same recipe with 17.79M positions and 3.00M Stockfish-19-labelled generation-4 positions.)

## UCI options

| Option | Type | Default | Range | Description |
|--------|------|---------|-------|-------------|
| `Hash` | spin | 256 | 1–65536 | Transposition table size in MB |
| `Threads` | spin | 3 | 1–16 | Number of search threads |
| `Move Overhead` | spin | 100 | 0-5000 | Time in milliseconds reserved for GUI and communication latency |
| `Ponder` | check | false | - | Signals that the engine supports pondering (pondering is driven by `go ponder` / `ponderhit`) |
| `Clear Hash` | button | - | - | Clears the transposition table |
| `UseNNUE` | check | true | — | Enables the embedded NNUE residual evaluation on top of HCE (set `false` for pure HCE) |
| `NNUEFile` | string | (empty) | — | Optional path to an external NNUE network file; when empty the embedded network is used |

Advanced search and evaluation parameters are also exposed as UCI spin options for tuning.

## Building

Requires a C++17 compiler with `std::thread` support (g++ or MinGW-w64).

Windows (PowerShell):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\build.ps1
```

The default output is `build\Stenka.exe`.

Manual build:

```bash
# Linux / macOS
g++ -std=c++17 -O3 -march=native -pthread -fno-exceptions -DNDEBUG -o Stenka src/engine/*.cpp
```

```powershell
# Windows (MinGW-w64)
g++ -std=c++17 -O3 -march=native -static -fno-exceptions -DNDEBUG -o build\Stenka.exe src\engine\*.cpp
```

`-march=native` optimises for the local CPU; drop it to build a portable binary.

## Testing

The regression suite requires Python 3 and g++:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\regress.ps1
```

It checks:

1. Perft counts on standard test positions
2. Tactical search: in the Qe5 position the engine must find a winning move at depths 5–10: `d4e5` (Be5) with HCE (`UseNNUE false`), and `e1e8` (Rxe8+), `d4e5` or `e1f1` with NNUE/default
3. `go nodes` node limit handling
4. Short UCI self-play smoke test
5. UCI ponder protocol: `go ponder`, `ponderhit`, `stop`, immediate move after a long ponder
6. Zobrist `key`/`pawnKey` consistency via random make/unmake games

## Project structure

```text
src/engine/   Engine sources (UCI, search, evaluation, position, bitboards, SEE, NNUE)
scripts/      Build and regression scripts
LICENSE       GNU General Public License v3.0
```

## License

```text
Stenka - UCI chess engine
Copyright (C) 2026 Nikolay Kralev

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
```
