# gpu-perft

Modern CUDA chess perft prototype with:

- legal chess move generation
- FEN input
- CLI execution
- GPU batched perft
- split perft output per move
- CMake-based build

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

By default, CMake uses `native` for `CMAKE_CUDA_ARCHITECTURES`.
Override it if you want a non-native or multi-architecture build.

## Run

Start position:

```bash
./build/gpu-perft --startpos --depth 6
```

Custom FEN:

```bash
./build/gpu-perft --fen "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1" --depth 6
```

Split perft:

```bash
./build/gpu-perft --startpos --depth 5 --split
```

CPU-only validation:

```bash
./build/gpu-perft --startpos --depth 5 --cpu
```

Run the GPU regression tests for totals and split mode with

```bash
ctest --test-dir build --output-on-failure
```

## Traversal

The default GPU search starts at the root and uses 40-byte positions.
Each warp reserves space for its children in one operation. When a level
exceeds its allocation, the host retries smaller groups of parents.
At two plies remaining, frontiers of at least 65,536 positions use fused
move generation and reply counting. Split searches carry the root move
index through the same traversal.

The CPU handles up to four remaining plies by default. Use
`--cpu-fallback-depth 0` to exercise CUDA on shallow searches.
For totals, `--launch-depth N` explicitly builds a CPU prefix leaving N
plies for CUDA. The prefix must fit in host memory. CUDA block sizes
default to 128 and are rounded down to whole warps within 32–256.
Counts use unsigned 128-bit integers on little-endian hosts with __int128 support.

Total searches enable per-level transposition merging by default. Within
each expansion batch, positions with identical piece placement, turn,
castling rights and relevant en passant state share one weighted subtree.
Split searches keep separate paths. Compare the two total modes with

```bash
./build/gpu-perft --startpos --depth 7 --no-cache
./build/gpu-perft --startpos --depth 7
```

Both should report 3195901860 nodes. Cached NPS counts all paths, including
those represented by a shared subtree.

The default uses packed move generation with a frontier limit of
4,194,304 positions.

- `--packed` mirrors ranks after each move and stages groups of 64 moves
  per thread in shared memory.
- `--no-packed` selects the original move generator.
- `--large-frontier` raises the cached frontier limit to 33,554,432 positions
  subject to a budget of 60% of free device memory.

Run `python3 scripts/bench_depth8.py` to compare all four combinations.
The script checks every count and reports median CLI throughput over
four timed runs per combination after one warmup each.
