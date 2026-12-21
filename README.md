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

### Cross-batch transpositions

Use `--leaf-tt` on packed, cached GPU totals to combine equivalent positions
across expansion batches with two plies left. Each entry stores a complete
position and a path count. Hash collisions require a full position comparison.
A busy slot or overflowing weight can create another representative for the
same position. All representatives contribute to the total. The table drains
before another batch could exceed its capacity and at search completion.

With the default frontier, additional device memory is capped at 224 MiB
through launch depth 7, 896 MiB at depth 8, and 7 GiB at greater depths.
The allocation shrinks according to available memory. No results persist
between runs. This option is experimental and disabled by default.

```bash
python3 scripts/bench_reference.py
python3 scripts/bench_reference.py --cases start9 kiwi7 pos3 --modes off batch leaf --runs 1
```

The benchmark checks node totals and reports search throughput and process
wall time. The modes select uncached traversal (`off`), per-batch merging
(`batch`), or per-batch merging with the cross-batch table (`leaf`).

### Short uncached measurements

The packed two-ply kernel reuses directional attack masks for pins and
counts legal replies directly. Compare it with the original reply counter
using the same executable and launch settings.

```bash
./build/gpu-perft --startpos --depth 8 --no-cache --timing --classic-count
./build/gpu-perft --startpos --depth 8 --no-cache --timing
ctest --test-dir build -R '^raw_' --output-on-failure
```

Both searches should return 84,998,978,956. The optional traversal timer
includes root packing, transfers, host scheduling, and kernels through
the totals download. It excludes device setup and workspace allocation.
The usual time and NPS still cover the whole search. For a direct comparison of the two reply counters use
`--materialize` in both runs. The classic counter uses full boards.

### Uncached move queue

With three plies remaining, packed uncached totals normally queue a 16-bit
parent index and a 16-bit move per child. A second kernel applies the move
and counts the last two plies. Both kernels use the same stream and share
a device-side length. The 64 MiB queue replaces two full board buffers
(320 MiB at the default capacity). Cached, split and classic searches
continue to materialize child boards. Small memory budgets fall back to
that path automatically.

Use `--materialize` to benchmark the previous handoff while keeping the
same reply counter. For alternating runs with count checks, use

```bash
python3 scripts/bench_reference.py --cases start9 --modes boards off --runs 3
```
