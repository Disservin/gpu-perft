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
| `chess_position.hpp` | The board that kernels work on and its two forms in memory |
| `chess_leaf.hpp`, `chess_bulk.hpp` | Counting one and two plies without a move list |
| `gpu_expand.hpp`, `gpu_merge.hpp`, `gpu_count.hpp` | Kernels |
| `side_key.hpp`, `parts.cpp` | Planning the parts of deep searches |
| `checkpoint.cpp` | Finished parts of long searches |
| `progress.cpp` | Reports of `--progress` |
| `gpu_perft.cu` | Memory, scheduling and several GPUs |
| `devices.cpp` | Choice of devices |
| `cli.cpp` | Known totals and parsing of numbers, shared by all programs |

All `chess_*` headers run on both the CPU and the GPU.

The separate program `mcperft` is in [mcperft](../mcperft). `main.cpp` plays the random
games and `controlled_mean.cpp` turns them into an estimate. It uses the move generator
and GPU searches from `src`.

`mcperft-cpu` and `mcperft-chess-library` do the same without CUDA. Both consist of the
driver `cpu_estimate.hpp` and a class that plays and counts: `native_game.hpp` uses the
move generator from `src`, `library_game.hpp` the independent one in
[perft/chess.hpp](../perft/chess.hpp). `cpu_games_test` compares the two.

## How a search runs

1. **Select the roots.** [run_perft](../src/perft.cpp) defaults to CPU
   execution for up to four remaining plies. For deeper totals the GPU
   starts at the root unless `--launch-depth N` leaves a prefix for the
   CPU. The CPU stores that prefix in host memory. In split mode the CPU
   makes each root move first and applies the fallback threshold to the
   remaining depth.
2. **Pack the board.** [PackedBoard](../src/chess_position.hpp) occupies 32 bytes.
   Three 64-bit planes encode piece types and a fourth records color. Unused
   codes hold the state: a rook that may still castle has a code of its own,
   and the en passant square is empty but white. A separate array holds a
   32-bit path weight or root index for each board. Kernels unpack both into a
   `Position` with explicit state. Packed generation mirrors ranks and swaps
   colors so the moving side always plays as White. Castling and en passant follow the same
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

After 14 random plies from startpos 17% of moves are irregular. Making them took 30
to 43% of the time of two startpos depth 16 parts. Pawns, bishops and queens that
capture a pawn attacking them used to be irregular as well. They only need a
correction by one, which saves about 4% at depth 16.

At depth 17, 21 to 49% of moves in three sampled tables were irregular, and making them
took more than half of the time for counting. About half of them attack a square next to the
opposing king. If such a move of a piece gives no check and changes no pin or blocked
line, the formula still holds for all replies but those of the king. So it is counted in
bulk without them, and [count_king_moves](../src/chess_leaf.hpp) adds the king's steps
and castling at about a third of the cost of a full count. This saves about 5% at depths
16 and 17. Pawn moves could be treated the same way, but that gained nothing more.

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
positions with three plies left. At two plies a table for the whole level would
cost more than bulk counting saves, but [small batches](#merging-queued-moves) can
merge. From depth 10 a second table, from depth
11 a third and from depth 12 a fourth merge the levels above, so repeated positions are not expanded
again in every batch. One kernel expands parents and inserts the children
without storing boards in between. Chunks of parents shrink as a table fills
up, so it cannot overflow. A full table drains, and the tables drain from the
top at the end. Each is allocated on first use and
sized from the number of parents, up to 2^27 positions (5 GiB) and subject to
free memory. A `CompactPosition` in a table takes 28 bytes, of which 24 are the
board: the occupied squares, then four bits for each piece. Its slots take 12
more. Positions leaving the last table are unpacked in batches before they are
counted, because counting reads each parent many times. Tables live for one
search. Cached NPS therefore measures all
represented paths, including repeated positions.

Castling rights are dropped before a position with up to four plies left enters a
table, if too many men stand between king and rook for anyone to castle in time. This
merges another 2.5% of the positions with three plies left at depths 16 and 17.
`castling_test` checks that perft stays the same.

Some levels have more unique positions than their table holds. Splitting them
arbitrarily repeats work, because equal positions then land in different fills
and are searched again. The split instead follows the side that is not moving.
A quiet move leaves its pieces alone, so all quiet predecessors of a position
agree on them.

- Every level sweeps its parents once per partition, up to 64. The partition
  depends on the pieces of the side that has just moved. That side waits during
  the next ply, so separate partitions have few children in common. A sweep
  updates a hash of these pieces from each move and makes only the children it
  keeps.
- If the parents are only a partition or a device's share themselves, the last
  level takes them in groups that share the waiting side's pawns and then all its
  pieces. Equal children arrive close together, and one sweep is enough. Only
  captures and group boundaries let duplicates through.

The growth of the level above predicts whether a level will overflow. Startpos
depth 11 finishes 0.99 billion positions at ply eight, all distinct. At depth 12, partitions by position hash finished 3.14 billion
positions for each filled table at ply eight. Following the waiting side
finishes 1.14 billion.

### Merging queued moves

Before the last table is counted, its positions are ordered by the pieces of the
waiting side. Positions that lead to equal children by quiet moves are then
usually in the same batch of 2^17. While queueing moves, a small table that is
cleared for every batch merges those that lead to the same board. It stores only
the queue item and the path count. Boards are compared in full by making the
other move again. The second kernel looks up the count of each queued move.

Startpos depth 11 queues 11.7 moves for each position with three plies left. Even
a table for the whole level would leave 9.3. Taking the parents of the last table
in groups instead of partitions left 19.1, because it scatters the waiting pieces.
Below a partition or a device's share too few moves can be merged, so all of them
are queued there.

Planned parts count these batches in two CUDA streams. The last moves of a batch leave
most of the device idle, which the next batch then uses. This saves 3% at depth 16. A
third stream saves almost nothing more.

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

Searches of depth 12 and up have run on several physical GPUs, see the
[benchmarks](../README.md#benchmarks). From that depth on, devices take
[planned parts](#planned-parts) by default instead of hash ranges.

The scaling of the shallower searches below is only estimated. Running each device's
share alone on an RTX 4090 gives the time that several of them should need. The
estimate excludes CUDA startup and contention on the host.

| Traversal | 1 GPU | 2 GPUs, estimated | 4 GPUs, estimated |
| --- | ---: | ---: | ---: |
| Startpos D9, uncached | 1.09 s | 0.55 s | 0.30 s |
| Startpos D10, default | 1.47 s | 0.85 s | 0.46 s |
| Startpos D11, default | 15.5 s | 7.9 s | 4.3 s |

### Planned parts

From depth 14 the highest shared table overflows. It then drains in arbitrary
order, and every level below searches repeated positions again. Planned searches
avoid this by giving each position with four plies left to one part, chosen by the
position itself. Equal positions there always meet, so the expensive levels below
repeat little. The cheaper levels above are repeated by several parts.

The choice uses a 64-bit [key](../src/side_key.hpp) of the side that has just
moved: its pieces on the first five ranks and its pawns on the second to fourth. A
part is a set of keys that agree in some of the bits. Older plans up to depth 16 left
out the fourth and fifth rank for pieces and used at most 28 bits. Checkpoints made
with them are recognized by their fingerprint and keep that plan. One move changes few bits, so the
GPU can tell which earlier positions may still lead to a part and drop all others.
It compares the key with that of the part. Each move puts at most one piece on a new
square and takes one from an old square, and captures only take, so counting the wrong
squares is enough for the pieces. A table of at most 2^24 entries holds the fewest
moves for the pawns. It is filled in under a millisecond for most parts. Listing all
keys instead took over a second for parts with 28 bits.
A position is also dropped if it needs a capture or move that it does not allow.
With three plies left, two moves may need the help of a capture. Then the other side
must be able to take a man that has to go, even if the first move opens a line. This
drops 29 to 55% of the positions seven plies before the end in four sampled parts.
Moves of the side that the key describes are compared before they are made, which
drops most useless children early.
A piece that has to leave a known square needs an unknown one to go to, or must be
captured. From depth 17, and for parts that did not fit, positions are also dropped if
no reply of the other side can make this possible. Other parts would only lose time.
These tests may keep useless positions but must never drop a useful one, which
`side_key_test` checks on random games.

[plan_parts](../src/parts.cpp) lists what each side can reach by moving alone.
The number of positions is close to the product of both, which predicts the size of
a part. It splits parts until they should fit into 24 GB. By this estimate, parts that
stay too large hold 0.01% of the positions at startpos depth 16 in 196,001 parts, and
1.1% at depth 17 in 969,472. The estimate leaves out captures, so parts whose keys miss
a piece can be many times larger. At depth 17 they take much of the time. With the older plan it was 22% at depth 16 in 119,019
parts, and would be 39% at depth 17. One side can reach
11.4 million boards in seven moves, so the last move is sampled there. The sample
follows a hash of the child. Sampling parents instead counted many children several
times, which made the depth 17 estimate 3.5 times too large. The plan does not depend on the device, so machines can share it. Its fingerprint is saved in checkpoints.

Levels finish from the top down, so tables take over the memory of finished ones.
The tables with four and six plies left must not overflow then. The level with five
plies left is swept once per hash range if it does not fit. A finished table only
needs its positions, so lower tables that have not been started take the memory of
its slots and whatever it did not use. From six plies left, finished positions first
move to the start of the memory, so that the rest is in one piece. The next table can
then use what all higher ones have left behind. The
pruning only bounds what the last plies can do. In sampled depth 17 parts 67 to 89% of
the positions with six plies left had no useful child. So when that table is full, all
its positions are checked by making their moves, and only the useful ones stay. Four
parts went from 213 to 145 s by this. If one of the two still overflows, the part is
[divided](../src/parts.cpp) by more bits of the key, also those that its plan left
out, and the counts of all pieces are added. Their sizes include captures: the chance that
a piece was taken on a square follows from how often the other side reaches it.
Together with the additional pruning, a depth 17 part went from 834 to 171 s. This does
not change the plan. Parts
with a single key cannot be divided like that. They are searched in ranges of the hash of the side that has
just moved, at the level that overflowed. With six plies left all levels above are
repeated, so each range should fill the table. How full it was sets the width of the
next range. If the table with four plies left overflows, the finished one with six
plies left stays where it is and only the levels between them are repeated for each
range. Dividing by the key comes first, since that also drops positions. Separate tables remain for ranges that are
still too large.

| Startpos D16 on an RTX 4090 | Separate tables | Now |
| --- | ---: | ---: |
| Part 5, divided by key | 215 s | 74 s |
| Part 7, two hash ranges | over 16 min | under 85 s |

Dividing by the fourth and fifth rank took one of the largest parts of depth 16
(29416) from 516 to 304 s, and the estimate with captures and the additional pruning
to 239 s. It had no other bits left, and ranges of the hash search
positions with four plies left again. Dividing such parts by the key of the other
side as well was measured and rejected. That side has two moves left at the level
that overflows, so its key drops few positions there.

Parents are expanded into a table in batches, and the host waits for the count of each
one. A batch may only have as many parents as the free space allows for. Planned parts
assume at most 64 children per parent on average instead of the 218 that a position
can have, so batches stay larger as a table fills up. If a table overflows after all,
the kernel drops positions but still counts them, and the search repeats with 218.

From depth 16 two more tables merge positions with eight and nine plies left.
Otherwise many batches expand the same ones, and the table below fills up with
repeated positions. The level with nine plies left has at most 96 million positions
and usually fits, so the next one can be swept in hash ranges. This matters most for
parts with few key bits, which need many positions of the upper levels.

| Startpos D16 on an RTX 4090 | Five tables | Seven tables |
| --- | ---: | ---: |
| Part 8 | 20 s | 14 s |
| Part 11 | 35 s | 19 s |
| Part 17 | over 200 s | 63 s |
| Part 20 | 83 s | 49 s |

These times include about 5 s of startup and planning, which a long run needs once.

Depth 17 adds one more table for positions with ten plies left. Without it, the table
with nine plies left overflowed in large parts and passed the same positions on many
times. These times include about 25 s of planning.

| Startpos D17 on an RTX 4090 | Seven tables | Eight tables |
| --- | ---: | ---: |
| Part 1, searched in two halves | 203 s | 94 s |
| Positions with seven plies left, each half | 9.7 billion | 1.4 billion |

Key bits also put parents of equal children into different parts, so
[merging queued moves](#merging-queued-moves) saves less in deep searches. With 17
or more bits at depth 16 it leaves about 90% of the moves and costs more than it
saves. A few batches of each large table are queued both ways to decide. Parts 0 to
59 of depth 16 took 1,311 s with this and the reuse of finished tables, against
1,495 s before.

Searching two parts together that differ in one key bit was measured and rejected.
They share little of the upper levels, so pairs of depth 16 took only 2 to 4% less
time than both parts alone. Larger parts for devices with more memory would gain
equally little.
`--timing` prints the time spent on filling each table.

| Startpos, one run each | Parts | Time | Positions with three plies left | Distinct |
| --- | ---: | ---: | ---: | ---: |
| D12 | 27 | 147 s | 9.75 billion | 9.18 billion |
| D13 | 249 | 1,484 s | 92.9 billion | 85.4 billion |

An earlier plan with a 24-bit key had 14,331 parts at depth 15. The first 20 predicted
39 hours, but 22% of the positions were in larger parts that this sample missed.

### Checkpoints

Checkpoints from depth 12 save planned parts. Below that, or with
`--checkpoint-parts`, `--checkpoint` divides a search by position hash at the same
ply as several GPUs do, but into parts that run one after another. Tables are drained at the end of
each part, so its count is final and only that number has to be saved. The file
is replaced atomically and ends with a checksum. Its version must change whenever
a hash that divides positions changes, since old parts would no longer fit.

Dividing higher up would repeat fewer plies but searches far more equal positions
in different parts. Startpos depth 12 in eight parts, estimated from the first
one to three parts, against 157 s undivided:

| Plies left at the division | Estimated time |
| --- | ---: |
| 4 | 164 s |
| 5 | 366 s |
| 6 | 446 s |

### Uncached totals

For example, startpos depth 9 normally expands six plies into batches of
parents. With three plies left, each parent generates moves for ply seven.
The queue stores an 18-bit parent index and a 14-bit move. The GPU reads
the queue length, applies each move and counts plies eight and nine. No host
read of the queue length is needed.

The queue holds up to 262,144 parents × 256 moves × 4 bytes, or 256 MiB.
It replaces two 144 MiB board buffers at the default frontier capacity.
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
| Startpos D12, default, not planned (one run) | not measured | 169.1 s | |

These times precede the [merging of queued moves](#merging-queued-moves). It was
compared with commit `5a26a3a` in alternating runs of one session. The machine ran
slower than for the table above, so only compare times within this table.

| Search | Before | After | Less time |
| --- | ---: | ---: | ---: |
| Startpos D10 (median of three) | 2.21 s | 1.87 s | 15% |
| Startpos D11 (median of three) | 18.3 s | 14.2 s | 22% |
| Kiwipete D8 (median of three) | 1.87 s | 1.49 s | 20% |
| Position 3 D11 (median of three) | 1.06 s | 0.97 s | 9% |
| Startpos D12, parts 5 to 8 of the plan (one run) | 29.3 s | 24.0 s | 18% |

Startpos D8 and D9, Kiwipete D7 and Position 3 D10 did not change beyond noise. The
whole of startpos D12, now planned by default, took 153.6 s in one run. It was not
timed before the change in the same session.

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

Fewer irregular moves do not help if the tests for them need more registers. Counting
moves that only change the king's own replies in bulk left 15% fewer, and the same
for moves along the line of a blocked slider 5% fewer. Neither gained anything
beyond noise over the pawn correction. Computing the legal moves earlier to keep
fewer sets alive did not gain either.

Three more ideas were measured and rejected. Carrying incomplete rounds of irregular
moves into the next batch cost 3%. Coalescing the queue writes gained 3% for
uncached startpos but lost 7% for Kiwipete, because it separates siblings.
Smaller register limits changed nothing beyond noise.

For every change, start with short count checks, then alternate baseline and
candidate runs on the same GPU. Compare median search time, traversal time
and memory use. If totals differ, isolate the first divergent root with
`--split` and compare against the [independent reference](../perft/perft.cpp)
before interpreting timing results. Retain the previous path until the new
one passes correctness and performance checks.
