# gpu-perft

See the [architecture overview and development plan](docs/architecture.md) for the search flow, memory layout, benchmark baseline and next steps.

Modern CUDA chess perft prototype with:

- legal chess move generation
- FEN input
- CLI execution
- GPU batched perft
- split perft output per move
- CMake-based build

## Benchmarks

All gpu-perft times are for the whole search, including about 0.15 s of CUDA
startup, which dominates the short ones. The default mode merges equal positions
in a transposition table (TT). Speeds divide all represented paths by the search
time, so they include repeated positions that were searched only once. A dash means
not measured or not applicable.

### GPUs

Time and speed from the start position with TT, on one GPU unless noted.

**Values marked *(est.)* are estimates and were never measured.** All others are
measured. How they were estimated is described below the table.

| Depth | Nodes | RTX 4090 | RTX 5090 | RTX PRO 6000 | GH200 | 4× GH200 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 84,998,978,956 | 0.200 s<br>426 bnps | 0.172 s<br>493 bnps | 0.129 s<br>657 bnps | *~0.3 s (est.)<br>~280 bnps (est.)* | *~0.2 s (est.)<br>~400 bnps (est.)* |
| 9 | 2,439,530,234,167 | 0.326 s<br>7.49 tnps | 0.240 s<br>10.2 tnps | 0.196 s<br>12.5 tnps | *~0.5 s (est.)<br>~5 tnps (est.)* | *~0.25 s (est.)<br>~10 tnps (est.)* |
| 10 | 69,352,859,712,417 | 1.74 s<br>39.9 tnps | 1.11 s<br>62.3 tnps | 0.968 s<br>71.7 tnps | 2.58 s<br>26.9 tnps | *~0.8 s (est.)<br>~90 tnps (est.)* |
| 11 | 2,097,651,003,696,806 | 14.2 s<br>148 tnps | 11.0 s<br>190 tnps | 9.91 s<br>212 tnps | *~26 s (est.)<br>~80 tnps (est.)* | *~7 s (est.)<br>~300 tnps (est.)* |
| 12 | 62,854,969,236,701,747 | 154 s<br>409 tnps | 119 s<br>530 tnps | 107 s<br>587 tnps | *~320 s (est.)<br>~200 tnps (est.)* | 79.7 s<br>789 tnps |
| 13 | 1,981,066,775,000,396,239 | 25 min<br>1335 tnps | *~17 min (est.)<br>~1900 tnps (est.)* | *~16 min (est.)<br>~2100 tnps (est.)* | *~47 min (est.)<br>~700 tnps (est.)* | *~12 min (est.)<br>~2800 tnps (est.)* |

- RTX 4090: 24 GB. Depth 11 is a median of three runs, depths 12 and 13 are single
  runs, and depths 8 to 10 are described [below](#tt-and-perft_gpu_2026). They come from
  different commits. Only depths 11 and 12 include the merging of queued moves, and
  they were measured while the machine ran slower than for the other rows.
  See the [comparison](docs/architecture.md#performance-baseline) of both versions.
- RTX 5090: 32 GB, 520 W power limit. Single runs of commit `5a26a3a`, from before
  the merging of queued moves.
- RTX PRO 6000 Blackwell: 96 GB, 600 W power limit. Single runs of commit
  `5a26a3a`, from before the merging of queued moves.
- GH200: 120 GB (sm_90). Single runs from before the merging of queued moves.
- *(est.)*: depth 13 scales each depth 12 time by 8.8, the growth on the RTX 4090
  before the merging of queued moves (169 s to 25 min). The other GH200 values
  scale the RTX 4090 times by the ratios at the measured depths and assume that four
  GPUs divide the work perfectly. Those for four GPUs at depths 8 and 9 are the least
  certain, since startup dominates them.

### Depths 14 to 16

The start position has been searched completely at depths 14, 15 and 16. The rows
marked *partial* are readings from single machines during the depth 16 search, while
their slices were unfinished.

| Depth | GPUs | Parts | Nodes | Time | Speed | Per GPU |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 14 | A couple of GH200s | 2,643 | 61,885,021,521,585,529,237 | 6,611 s (1 h 50 min) | 9,360 tnps | – |
| 14 | 2× A100 PCIe 40 GB | 2,643 | 61,885,021,521,585,529,237 | 19,188 s (5 h 20 min) | 3,230 tnps | 1,610 tnps |
| 15 | 2× A100 PCIe 40 GB | 20,283 | 2,015,099,950,053,364,471,960 | 218,498 s (60 h 42 min) | 9,220 tnps | 4,610 tnps |
| 16 | Rented, mostly RTX 5090s | 119,019 | 65,073,183,621,178,338,658,272 | 418,116 s (116 h 9 min), summed | 156,000 tnps per machine | – |
| 16, *partial* | 8× RTX 5090 | – | – | – | 273,000 tnps | 34,100 tnps |
| 16, *partial* | 8× RTX PRO 6000 Blackwell Workstation Edition | – | – | – | 371,000 tnps | 46,400 tnps |

- Depth 14: both counts match the known total. The exact number of GH200s was not
  recorded, so there is no speed per GPU for them.
- Depth 15: the count matches the known total. The search was interrupted and continued
  from its checkpoint, and the time includes the 80,243 s before that. At the end one
  GPU was idle while the other finished the last part, which took over 26 minutes.
- Depth 16: the parts were divided into 16 [slices](#run), which ran on rented machines.
  The time is the sum of the run times of all slices. Several slices ran at once, so the
  search finished sooner than that. The number of GPUs also changed between 1 and 16 per
  slice, so the speed is an average per machine and not per GPU. Whole slices averaged
  105,000 to 218,000 tnps. They used different commits, from `a158cd7` to `ed0cbf4`.
- *Partial*: average speeds of commit `b998e0b` for both cards, which may vary depending
  on the part of the slice being processed. The RTX 5090s reached 326,000 tnps over the
  last 5 minutes.

### TT and perft_gpu_2026

Searches with TT and without it (`--no-cache`, which visits every path) on the
RTX 4090, compared with [perft_gpu_2026](https://github.com/ankan-ban/perft_gpu_2026)
on the same card. The ratio is its time divided by ours, so above 1× gpu-perft is
faster. The TT gain is our time without TT divided by the one with it.

| Position | Depth | gpu-perft<br>TT | perft_gpu_2026<br>TT | Ratio<br>TT | gpu-perft<br>no TT | perft_gpu_2026<br>no TT | Ratio<br>no TT | TT gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Startpos | 8 | 0.200 s | 0.016 s | 0.08× | 0.214 s<br>397 bnps | 0.101 s | 0.47× | 1.1× |
| Startpos | 9 | 0.304 s | 0.214 s | 0.70× | 1.36 s<br>1.79 tnps | 2.70 s | 2.0× | 4.2× |
| Startpos | 10 | 1.32 s | 2.97 s | 2.3× | 35.0 s<br>1.98 tnps | 93.6 s | 2.7× | 20× |
| Startpos | 11 | 11.3 s | 40.9 s | 3.6× | – | – | – | – |
| Kiwipete | 7 | 0.216 s<br>1.73 tnps | – | – | 0.307 s<br>1.22 tnps | – | – | 1.4× |
| Kiwipete | 8 | 1.25 s<br>12.4 tnps | – | – | – | – | – | – |
| Position 3 | 10 | 0.261 s<br>3.30 tnps | – | – | 1.80 s<br>479 bnps | – | – | 6.9× |
| Position 3 | 11 | 0.605 s<br>24.2 tnps | – | – | 26.6 s<br>550 bnps | – | – | 44× |

- Kiwipete: `r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1`,
  374,190,009,323 nodes at depth 7 and 15,493,944,087,984 at depth 8.
- Position 3: `8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1`, 860,322,602,309 nodes at
  depth 10 and 14,621,463,323,674 at depth 11.
- gpu-perft, startpos with TT: medians of three runs of commit `6eb021b`. The
  [GPUs](#gpus) table has times from other commits, and the TT gain uses those.
- gpu-perft, all others: from before the merging of queued moves. Startpos 9 and 10,
  Position 3 depth 10 and Kiwipete depth 7 without TT are medians of three runs. The
  rest are single runs, as are the startpos times at depths 8 to 10 in the
  [GPUs](#gpus) table.
- perft_gpu_2026 with TT: the times it prints, from a release build of commit `9983668`
  with the MSVC-only `/Zc:preprocessor` flags removed so that it compiles on Linux, on a
  machine with 20 GB of memory available to WSL. Medians of three runs, except for a
  single run at depth 11. It used `-ld 8`, as in its own RTX 4090 results.
- perft_gpu_2026 without TT: from its older commit `cb18c41`, a median of three runs
  except for a single run at depth 10.

With TT, the two programs time different things. Our times include about 0.15 s of CUDA
startup, while perft_gpu_2026 leaves out its startup and table allocation. It also
searches all lower depths first and keeps their table entries. This matters most at
depths 8 and 9.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

By default, CMake uses `native` for `CMAKE_CUDA_ARCHITECTURES`.
Override it if you want a non-native or multi-architecture build.

`-DGPU_PERFT_CUDA=OFF` builds only the [CPU estimators](#without-a-gpu) and the CPU
tests, and does not need CUDA.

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

Several GPUs:

```bash
./build/gpu-perft --startpos --depth 12 --gpus all
./build/gpu-perft --startpos --depth 12 --gpus 0,2
```

`--gpus` takes `all` or a comma-separated list of CUDA device numbers. Without
it only device 0 is used. All modes except `--no-packed` support several GPUs,
and work is divided by cores times clock. Searches with fewer than four plies
on the GPU use only the first device of the list. Repeating a number, as in
`0,0`, starts several workers on one device. That is slower and only useful for
testing. With `--timing` every worker prints its own traversal time.

Long searches can report their state to stderr every five seconds:

```bash
./build/gpu-perft --startpos --depth 13 --progress
```

```
12.4% | 2515/20283 parts | 1.41e4 tnps (5 min: 1.38e4) | 4:58:10 elapsed | 35:06:00 left, done Thu 14:20
  GPU 0: part 2516, 4 plies left, 6 s | GPU 1: part 2517, 5 plies left, 2 s | 3 oversized
```

On a terminal the lines are updated in place, unless `--timing` prints between
them. The time left is based on the known totals for startpos up to depth 16.
Other searches use the estimated sizes of finished parts, and show no time left
if they are not divided into parts. Times are in hours, minutes and seconds. The
second line only appears for searches in parts. Oversized parts did not fit into
memory at once and take longer. The result never depends on any of this.

Very long searches can be interrupted and continued:

```bash
./build/gpu-perft --startpos --depth 14 --progress --checkpoint start14.txt
```

The search is divided into parts that count separate paths. The file keeps the
count of every finished part, and the same command continues with the missing
ones. Stopping loses only the parts in progress. Several GPUs each take the next
missing part, and the list of GPUs may change between runs. A file that is damaged
or belongs to another search is refused.

From depth 12 the parts are [planned](docs/architecture.md#planned-parts) so that
they repeat little work. Startpos has 288 parts at depth 13, 3,962 at depth 14 and
28,990 at depth 15, mostly of a few seconds each. Depth 15 took 61 hours on
[two A100s](#depths-14-to-16). Searches without a checkpoint are planned from depth 12 as
well, or from depth 8 with `--plan`.

Files up to depth 16 from before the plan used the fourth and fifth rank keep their
older plan, which is recognized from the file or the first `--import`. Part numbers
differ between the two, so machines that share a search must all use the same one.

`--checkpoint-parts <n>` divides by position hash into n parts instead, which
repeats much more in deep searches. It also continues files of depth 12 and up
from before parts were planned. Checkpoints work for packed totals only.

Several machines can share a search without a connection between them. Give each
its own parts and file, then combine the files:

```bash
./build/gpu-perft --startpos --depth 15 --checkpoint a.txt --part-range 0-14494
./build/gpu-perft --startpos --depth 15 --checkpoint b.txt --part-range 14495-28989
./build/gpu-perft --startpos --depth 15 --checkpoint a.txt --import b.txt
```

The last command also searches any parts that are still missing. Files made with a
different plan are refused.

[remote_run.py](scripts/remote_run.py) runs such a range on a rented machine over
ssh. It checks out branch `main` there, builds it and copies the checkpoint to `runs/`
every 30 seconds. If the machine is lost, the same job continues on the next one:

```bash
scripts/remote_run.py a "ssh -p 12345 root@1.2.3.4" --depth 16 --parts 0-12250
scripts/remote_run.py a "ssh -p 23456 root@5.6.7.8"
```

A job keeps the commit it started with. With `--update` it stops, saves its parts and
continues with the newest commit of its branch.

The machine needs `nvcc`, for example from an `nvidia/cuda` devel image. The script
never stops a machine, so destroy it when the job is finished.

[vast_run.py](scripts/vast_run.py) does all of this for the 16 slices of depth 16 on
[Vast.ai](https://vast.ai). It rents interruptible RTX 5090 machines for at most the
given dollars per GPU and hour, including storage but not traffic, and runs one
unfinished slice on each:

```bash
scripts/vast_run.py --max-price 0.35 --dry-run
scripts/vast_run.py --max-price 0.35 --max-instances 4 --min-gpus 4
```

The first command only shows the offers. Bids are 13% over the minimum, or as given with
`--bid-margin`, but never over the limit. You pay what you bid. The script waits if
nothing is cheap enough, replaces lost machines and destroys those it no longer needs.
Ctrl-C destroys all of them. If the script is killed, they keep running until it is
started again. It needs the `vastai` command with an API key, and an ssh key that is
registered there. Slices that `remote_run.py` is watching are skipped.

Run the GPU regression tests for totals and split mode with

```bash
ctest --test-dir build --output-on-failure
```

## Estimates

[mcperft](mcperft) estimates totals from random games, for depths that take too long to count
or to check a finished count. It is built together with `gpu-perft`:

```bash
./build/mcperft --startpos --depth 16
./build/mcperft --startpos --depth 16 --seconds 600 --seed 2 --progress
./build/mcperft --fen "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1" --depth 12 --games 10000000
```

Every game plays random legal moves, all equally likely, and multiplies the numbers
of legal moves. The last plies are counted exactly. From the start position the known
totals of lower depths make the estimate much more precise.

| Option | Meaning |
| --- | --- |
| `--seconds <n>` | Stop after the batch that reaches this time, 60 by default |
| `--games <n>` | Stop after this many games, without a time limit unless `--seconds` is given too |
| `--exact-plies <n>` | Last plies to count exactly, 4 by default |
| `--seed <n>` | Selects the random games, 1 by default. Use another one for independent games |
| `--batch <n>` | Games to play at once, 1,048,576 by default |
| `--no-controls` | Do not use the known totals of lower depths |
| `--cpu`, `--gpus`, `--progress` | As in `gpu-perft` |

It prints the estimate with its standard error and, if the total is known, the
difference. Equal positions are never merged and there are no parts, so an estimate
checks both. It uses the same move generator as `gpu-perft` and cannot reveal errors
in that.

### Without a GPU

Two more programs estimate on all CPU cores and do not need CUDA:

```bash
./build/mcperft-cpu --startpos --depth 16
./build/mcperft-chess-library --startpos --depth 16 --seconds 600 --progress
```

- `mcperft-cpu` uses the move generator of `gpu-perft`, including its counting of two
  plies at once.
- `mcperft-chess-library` uses [chess.hpp](perft/chess.hpp) from
  [chess-library](https://github.com/Disservin/chess-library). It is slower, but it can
  reveal errors in the move generator of `gpu-perft`.

They take the options above except `--batch`, `--cpu` and `--gpus`, and `--threads <n>`,
which is all threads by default. With `--games` the result does not depend on the number
of threads. `--exact-plies` is 2 by default, which was the most precise for a given time.

They are compiled for the CPU of the build machine. Use `-DGPU_PERFT_NATIVE=OFF` if they
have to run on others.

## Traversal

The default GPU search starts at the root and stores boards in 32 bytes,
plus 4 bytes for a path count.
Each warp reserves space for its children in one operation. When a level
exceeds its allocation, the host retries smaller groups of parents.
At two plies remaining, frontiers of at least 65,536 positions use fused
move generation and reply counting. Split searches carry the root move
index through the same traversal.

The CPU handles up to four remaining plies by default. Use
`--cpu-fallback-depth 0` to exercise CUDA on shallow searches.
For totals, `--launch-depth N` explicitly builds a CPU prefix leaving N
plies for CUDA. The prefix must fit in host memory. CUDA block sizes
default to 256 from Hopper (sm_90) on and to 128 on older architectures.
`--threads N` overrides this, rounded down to whole warps within 32–256.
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

Packed, cached GPU totals from depth 8 also combine equivalent positions
across expansion batches. Use `--leaf-tt` to force this at lower depths or
`--no-leaf-tt` to disable it. Each entry stores a complete position and a path
count. Hash collisions require a full position comparison. A busy slot or
overflowing weight can create another representative for the same position.
All representatives contribute to the total. A table drains before another
batch could exceed its capacity and at search completion.

Tables are allocated on first use and sized from the search. Each may take up
to 160 MiB through depth 7, 1.25 GiB at depth 8 and 5 GiB beyond. Depth 10 uses
two tables, depth 11 three and greater depths four. Allocations shrink according to
available memory. No results persist between runs.

```bash
python3 scripts/bench_reference.py
python3 scripts/bench_reference.py --cases start9 kiwi7 pos3 --modes off batch leaf --runs 1
```

The benchmark checks node totals and reports search throughput and process
wall time. The modes select uncached traversal (`off`), the default (`batch`),
or cross-batch tables at any depth (`leaf`).

### Short uncached measurements

The packed two-ply kernel counts replies to most moves in bulk, without making
them. Compare it with the original reply counter using the same executable and
launch settings.

```bash
./build/gpu-perft --startpos --depth 8 --no-cache --timing --classic-count
./build/gpu-perft --startpos --depth 8 --no-cache --timing
ctest --test-dir build -R '^raw_' --output-on-failure
```

Both searches should return 84,998,978,956. The optional traversal timer
includes root packing, transfers, host scheduling, and kernels through
the totals download, as well as loading the kernels on first use. It excludes
device setup and workspace allocation.
The usual time and NPS still cover the whole search. For a direct comparison of the two reply counters use
`--materialize` in both runs. The classic counter uses full boards.

### Move queue

With three plies remaining, packed totals queue an 18-bit parent index and a
14-bit move per child. A second kernel applies the move and counts the last two
plies. Both kernels use the same stream and share a device-side length. The
256 MiB queue replaces two full board buffers (288 MiB at the default
capacity). Split and classic searches continue to materialize child boards.
Small memory budgets fall back to that path automatically.

Use `--materialize` to benchmark the previous handoff while keeping the
same reply counter. For alternating runs with count checks, use

```bash
python3 scripts/bench_reference.py --cases start9 --modes boards off --runs 3
```

## Credits

The early design of this project was based on
[perft_gpu_2026](https://github.com/ankan-ban/perft_gpu_2026) by Ankan Banerjee,
in particular the host-driven breadth-first search and the fused kernel for the
last two plies. The bitboard move generation in `src/chess_movegen.hpp` and
`src/chess_attacks.hpp` is still partly adapted from it. It is available under the
[MIT License](licenses/perft_gpu_2026.txt).

## License

This project is available under the [MIT License](LICENSE).
