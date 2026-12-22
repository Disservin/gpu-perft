# GPU perft architecture and development plan

This covers the GPU engine and the CPU
reference path. The final section lists proposed work.

## Overview

Perft counts legal sequences of exactly *d* half-moves from a chess position.
Depth zero returns one. A position with no legal moves contributes zero if
any depth remains. Two different sequences that reach the same board both
count, even when the engine evaluates their shared continuation only once.

The CPU parses the FEN, chooses where to start GPU work and schedules batches.
The GPU expands one ply at a time within each batch. Near the leaves, it
counts replies directly to avoid storing the largest levels of the tree.
The host combines the results into a total or a breakdown by root move.

```mermaid
flowchart TD
    A[FEN or start position] --> B{Search selection}
    B -->|CPU or shallow| C[CPU recursive perft]
    B -->|GPU| D[Pack and upload roots]
    D --> E[Visit a bounded batch]
    E -->|More plies| F[Expand legal moves]
    F --> G[Optionally merge equal children]
    G --> E
    E -->|Three plies, packed total| H[Queue parent indices and moves]
    H --> I[Apply moves and count two plies]
    E -->|Two plies, large batch| I
    E -->|One ply| J[Count legal moves]
    I --> K[Accumulate 128-bit totals]
    J --> K
    C --> L[Print nodes and timing]
    K --> L
```

## Source layout

| Files in `src` | Contents |
| --- | --- |
| `main.cpp`, `perft.cpp`, `chess.cpp` | Command line, choice of CPU or GPU, FEN |
| `chess_attacks.hpp`, `chess_movegen.hpp` | Attack sets, pins and checks, legal moves |
| `chess_position.hpp` | The packed 40-byte board |
| `chess_leaf.hpp`, `chess_bulk.hpp` | Counting one and two plies without a move list |
| `gpu_expand.hpp`, `gpu_merge.hpp`, `gpu_count.hpp` | Kernels |
| `gpu_perft.cu` | Memory, scheduling and several GPUs |

All `chess_*` headers run on both the CPU and the GPU.

## How a search runs

1. **Select the roots.** [run_perft](../src/perft.cpp) defaults to CPU
   execution for up to four remaining plies. For deeper totals the GPU
   starts at the root unless `--launch-depth N` leaves a prefix for the
   CPU. The CPU stores that prefix in host memory. In split mode the CPU
   makes each root move first and applies the fallback threshold to the
   remaining depth.
2. **Pack the board.** [Position](../src/chess_position.hpp) occupies 40 bytes.
   Three 64-bit planes encode piece types and a fourth records color.
   Two 32-bit fields hold game state and either a path weight or a root
   index. Packed generation mirrors ranks and swaps colors so the moving
   side always plays as White. Castling and en passant follow the same
   transformation. Move clocks do not affect perft.
3. **Expand a batch.** Each GPU thread generates legal moves for a parent.
   A warp scans its 32 move counts and reserves output space with one
   atomic operation. Threads stage up to 64 moves each in shared memory
   and regenerate later groups when necessary. The host reads the child
   count for ordinary board expansion. If the output exceeds capacity,
   it retries smaller parent ranges before adding anything to the total.
4. **Finish near the leaves.** The ordinary path fuses the last two plies
   for batches of at least 65,536 positions. Smaller batches expand once
   more and count one ply. Two plies are counted mostly
   [in bulk](#counting-two-plies-in-bulk), without making the moves.
5. **Reduce counts.** Threads apply path weights and combine results within
   a warp when they share a destination. Mixed split warps contribute to
   the appropriate root totals individually. GPU totals use two 64-bit
   words with carry and overflow detection. The host prints unsigned
   128-bit counts.

## Where the execution paths differ

| Mode | Work shared across positions | Final expansion |
| --- | --- | --- |
| Default total | Equal children within batches, and across batches from depth 8 | Weighted move queue |
| `--leaf-tt`, `--no-leaf-tt` | Forces sharing across batches on or off | Weighted move queue |
| `--no-cache` | None | Move queue |
| `--materialize` | As selected | Full child boards for comparison |
| `--split` | Separate counts per root move | Full child boards |

### Counting two plies in bulk

Most moves change the opponent's reply count only through their two squares.
[count_regular](../src/chess_bulk.hpp) computes the number of replies `N` if
the mover passed, and a value `P` for every square in six bit planes. The
replies to a regular move are then `N + P(from) - P(to)`, plus a constant for
captures. Population counts sum whole destination sets at once.

A move is irregular if it may affect checks, pins or the squares around the
opposing king, if it stays on a line shared with an attacking slider, or if it
is a promotion, castling or en passant. Those moves are made and passed to
[count_replies](../src/chess_leaf.hpp). They are 11% of moves for startpos
depth 9, 29% for Kiwipete depth 7 and 48% for Position 3 depth 10. Each warp
collects them in shared memory and drains them together, so lanes with few
moves do not idle.

`count_replies` has no loop over pieces. Two sliders never reach the same
square in one direction, so the population count of a directional fill is the
exact number of moves. Full adders combine the sets before counting bits.

### Cached totals

The per-batch table groups children when at least four plies remain and the
batch has at least 256 parents. A hash locates candidates. Equality requires
matching piece planes, color and state. If five paths reach one position
with 400 continuations, the representative contributes 2,000 nodes. If a
32-bit weight would overflow, another representative can hold the remaining
paths.

Shared tables retain representatives across batches. The last one holds
positions with three plies left. Sharing at two plies would cost more in table
lookups than bulk counting saves. From depth 10 a second table, from depth
11 a third and from depth 12 a fourth merge the levels above, so repeated positions are not expanded
again in every batch. One kernel expands parents and inserts the children
without storing boards in between. Chunks of parents shrink as a table fills
up, so it cannot overflow. A full table drains, and the tables drain from the
top at the end. Each is allocated on first use and
sized from the number of parents, up to 2^28 positions (14 GiB) and subject to
free memory. Tables live for one search. Cached NPS therefore measures all
represented paths, including repeated positions.

Some levels have more unique positions than their table holds. Splitting them
arbitrarily repeats work, because equal positions then land in different fills
and are searched again. The split instead follows the side that is not moving.
A quiet move leaves its pieces alone, so all quiet predecessors of a position
agree on them.

- The last level takes its parents in groups that share the waiting side's
  pawns and then all its pieces. Equal children arrive close together, and one
  sweep is enough. Only captures and group boundaries let duplicates through.
- Levels above sweep their parents once per partition, up to 64. The partition
  depends on the pieces of the side that has just moved. That side waits during
  the next ply, so separate partitions have few children in common.

The growth of the level above predicts whether a level will overflow. Startpos
depth 11 finishes 1.05 billion positions at ply eight, of which 0.99 billion
are distinct. At depth 12, partitions by position hash finished 3.14 billion
positions for each filled table at ply eight. Following the waiting side
finishes 1.14 billion.

### Device and host memory

Hash tables stay in device memory. Random reads of host memory reached 51 million
per second over PCIe 3.0 x16, against 8.5 billion on the RTX 4090. Sequential
copies ran at 10 to 14 GB/s, which is enough to stream finished levels.

The tables share one pool, used as a stack. Only one table is filled at a time.
When it is full, its slots are released and the level below is searched to the
end before it is filled again. Small levels stay in the pool. Larger ones move
to the host and return in chunks of 2^20 positions. Parents of the last table are
grouped on the device before the copy, since the host is only read in order.

| Startpos D12, one or two runs | Time |
| --- | ---: |
| Separate tables, each allocated while the others stay | 430 s |
| Shared pool, `--host-memory 0` | 238 s |
| Shared pool and host memory | 168 s |

The separate tables depended on how much memory was free. Rounding sizes to
powers of two could leave the last table with only 2^24 positions, which then
searched 29 billion positions at ply nine, of which 9.2 billion are distinct.

### Several GPUs

With `--gpus`, one thread per device runs the same search. All devices repeat
the first plies, which take little time. At one fixed ply each device then
keeps only the positions whose hash falls into its range. The ranges cover all
hashes without overlap and the choice depends only on the position, so every
path is counted once. This holds even if devices have different memory or merge
different positions. No data moves between devices, and the host adds up their
totals.

Uncached searches divide after four plies, or with three plies left if that
comes first. Searches with one shared table divide its positions, so equal
positions meet on one device. Searches with two or more tables divide the level
above the last one by the side that has just moved, as partitions do. Devices
then rarely search the same position in the last table. Ranges are proportional
to cores times clock.

This has not been run on more than one physical GPU. Running each device's
share alone on an RTX 4090 gives the time that several of them should need. The
estimate excludes CUDA startup and contention on the host.

| Traversal | 1 GPU | 2 GPUs, estimated | 4 GPUs, estimated |
| --- | ---: | ---: | ---: |
| Startpos D9, uncached | 1.09 s | 0.55 s | 0.30 s |
| Startpos D10, default | 1.47 s | 0.85 s | 0.46 s |
| Startpos D11, default | 15.5 s | 7.9 s | 4.3 s |

### Uncached totals

For example, startpos depth 9 normally expands six plies into batches of
parents. With three plies left, each parent generates moves for ply seven.
The queue stores an 18-bit parent index and a 14-bit move. The GPU reads
the queue length, applies each move and counts plies eight and nine. No host
read of the queue length is needed.

The queue holds up to 262,144 parents × 256 moves × 4 bytes, or 256 MiB.
It replaces two 160 MiB board buffers at the default frontier capacity.
The engine falls back to full boards for small memory budgets, standard
generation, or the classic reply counter.

## Performance baseline

Median whole-search times on the RTX 4090 from three alternating CLI runs,
except where noted. The previous engine is commit `4624cdb`. All totals agree.

| Search | Previous | Current | Speedup |
| --- | ---: | ---: | ---: |
| Startpos D9, uncached | 4.758 s | 1.356 s | 3.5× |
| Kiwipete D7, uncached | 0.568 s | 0.307 s | 1.9× |
| Position 3 D10, uncached | 2.392 s | 1.790 s | 1.3× |
| Startpos D9, default | 1.431 s | 0.321 s | 4.5× |
| Kiwipete D8, default | 8.544 s | 1.306 s | 6.5× |
| Startpos D10, default (previous: one run) | 34.606 s | 1.729 s | 20× |
| Startpos D11, default (one run) | not measured | 15.8 s | |
| Startpos D12, default (one run) | not measured | 169.1 s | |

Uncached startpos D9 now runs at 1,799 GN/s. The externally reported
841 GN/s is a comparison target. Its timing boundaries have not been
independently verified. Keep cached results separate from uncached results.
About 0.16 s of every search is device setup.

Reproduce the comparison from the repository root after building.

```bash
ctest --test-dir build --output-on-failure
python3 scripts/bench_reference.py --cases start9 --modes boards off --runs 3
```

The benchmark checks each total. CLI search time includes setup and
allocation. `--timing` separately measures traversal from root packing
through totals download. Process wall time also includes CLI startup.

## Development plan

| Priority | Work | Evidence needed to keep the change |
| --- | --- | --- |
| 1. Make fewer moves irregular | Position 3 still makes 48% of its moves, mostly rook moves near the king. Recount only the king's moves when nothing else changed. | A lower irregular share in `count_regular` and faster Position 3 and Kiwipete searches. |
| 2. Shrink the per-parent work | Bulk counting takes most of the leaf kernel and spills registers. Reorder it to keep fewer sets alive. | Fewer stack accesses in the generated code and lower traversal time. |
| 3. Speed up the queue producer | It takes about 0.12 s of startpos D9. Its scattered 4-byte writes cost about 0.045 s. | Lower uncached time with the same totals. |
| 4. Cheaper table inserts | Tables account for about a quarter of startpos D11. Each insert touches several random cache lines. | Lower traversal time at depth 10 and 11 with full position comparison kept. |

Three ideas were measured and rejected. Carrying incomplete rounds of irregular
moves into the next batch cost 3%. Coalescing the queue writes gained 3% for
uncached startpos but lost 7% for Kiwipete, because it separates siblings.
Smaller register limits changed nothing beyond noise.

For every change, start with short count checks, then alternate baseline and
candidate runs on the same GPU. Compare median search time, traversal time
and memory use. If totals differ, isolate the first divergent root with
`--split` and compare against the [independent reference](../perft/perft.cpp)
before interpreting timing results. Retain the previous path until the new
one passes correctness and performance checks.
