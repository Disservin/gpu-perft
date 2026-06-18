# GPU Chess Perft Implementation Guide

## Goals

- Keep legality and perft correctness non-negotiable.
- Keep host and device move generation sharing the same semantics.
- Make the codebase easy to profile and evolve.
- Document which classic chess optimizations are worth porting to the GPU, and which are not.
- Explicitly compare this repo with `/home/max/Github/perft_gpu` so future work is deliberate rather than accidental copy-paste.

## Current Repository Shape

This repo is intentionally split into small units:

- `src/chess_types.hpp`: board state, move type, constants, bit helpers.
- `src/chess_movegen.hpp`: attack generation, legality checks, move making.
- `src/chess.cpp`: FEN parsing and UCI formatting.
- `src/perft.cpp`: CPU perft, frontier construction, split orchestration.
- `src/gpu_perft.cu`: CUDA batch execution.
- `src/main.cpp`: CLI only.

That split matters because move generation is the load-bearing component. All optimizations should preserve a simple contract:

1. Produce pseudo-legal moves cheaply.
2. Reject illegal moves correctly.
3. Make the same move representation valid on CPU and GPU.
4. Keep the board layout POD-friendly for host/device copies.

## Baseline Data Layout

The current board model is a conventional bitboard layout:

- `pieces[color][piece]`
- `occupied[color]`
- `occupied_all`
- `side_to_move`
- `castling_rights`
- `ep_square`
- `halfmove_clock`
- `fullmove_number`

This is the right baseline for a GPU perft tool:

- no pointers inside the board object
- trivially copyable between host and device
- occupancy queries are cheap
- attack generation stays branch-light for non-sliders

### Move Encoding

The current `Move` struct is now a 16-bit packed move:

- 6 bits: `from`
- 6 bits: `to`
- 4 bits: move kind

The move kind distinguishes:

- quiet
- double push
- king castle
- queen castle
- capture
- en passant
- promotion by piece
- promotion-capture by piece

This keeps every move in 2 bytes while still encoding all perft-relevant semantics with no auxiliary state.

### Recommendation

Keep the public type 16 bits wide unless a later feature proves it insufficient. Do not widen moves to 64 bits. On both CPU and GPU that would double move-list traffic for little benefit.

For this repo, the next step is still not “pack harder”; it is “avoid generating and storing unnecessary moves.”

## Current Move Generation Strategy

The current implementation uses:

- precomputed attack patterns for kings, knights, and pawns
- direct ray stepping for bishops, rooks, and queens
- `make_move()` plus `is_in_check()` to filter pseudo-legal moves into legal moves

This is a conservative baseline. It is slower than a mature engine move generator, but it has good properties:

- easy to verify
- no large lookup tables
- identical logic on host and device
- low integration risk

It is the correct starting point.

## How Popular Chess Engines Usually Optimize Move Generation

### 1. Magic Bitboards

Magic bitboards are the mainstream CPU solution for sliding attacks.

Idea:

1. For each square, define a relevant occupancy mask for rook or bishop rays.
2. Compress the occupied subset on those rays into an index via multiplication by a carefully chosen magic number.
3. Use the index to look up the precomputed attack bitboard.

Why engines like them:

- constant-time slider attacks
- few branches
- excellent CPU cache behavior when tuned well
- straightforward queen attacks as `rook_attacks | bishop_attacks`

Costs:

- table generation complexity
- larger read-only tables
- some sensitivity to memory placement and cache locality

For CPU engines, magics are boring, proven, and usually the default choice.

### 2. Fancy Magics

“Fancy” magics reduce table footprint by giving each square its own table segment and shift, instead of forcing a fixed-size table per square.

Benefits over plain magics:

- much smaller total table size
- better cache residency
- same conceptual model at the call site

Common variants:

- plain magics: simple, large tables
- fixed-shift fancy magics: smaller tables, still direct indexing
- byte-lookup fancy magics: even smaller tables by indirection or compressed lookup

On CPU, fancy magics are often the best long-term choice once the generator is already stable.

### 3. Hyperbola Quintessence

Hyperbola Quintessence computes slider attacks from arithmetic on occupancy bitboards rather than table lookup.

High level:

- isolate occupied squares on a line
- use forward and reverse subtraction tricks
- xor / combine results to recover attacks

Why people use it:

- no big magic tables
- elegant for ranks, files, and diagonals
- competitive on some CPUs and codebases

Trade-offs:

- harder to read than magics once fully optimized
- usually more instruction-heavy than a cached magic lookup
- often excellent as a “small tables, decent speed” alternative, but not always the fastest path

### 4. Fill / Prefix Methods (Kogge-Stone, Dumb7Fill, etc.)

These methods propagate rays with repeated shift-and-mask operations.

Why they matter:

- naturally bit-parallel
- do not require magic tables
- can map well to SIMD and GPU-style execution

Why engines use them less often on CPU per move:

- they usually do more arithmetic than a good magic lookup
- per-piece attack extraction is not always as cache-cheap as magics

They are still very relevant for GPU work.

## What `/home/max/Github/perft_gpu` Uses

From that codebase:

- board representation is a compact 6-bitboard form (`HexaBitBoardPosition`)
- move representation is 4 bytes (`struct Move` with `src`, `dst`, `capturedPiece`, `flags`)
- move generation supports both Kogge-Stone-style fills and magic-based slider attacks
- it carries three magic variants:
  - plain magics
  - fixed-shift fancy magics
  - byte-lookup fancy magics
- it also includes transposition-table machinery and explicit GPU tree expansion infrastructure

The project README states:

- two slider strategies: Kogge-Stone and magics
- three magic variants: plain, fixed-shift fancy, byte-lookup fancy
- approximate table sizes: 2.3 MB, 760 KB, and 150 KB respectively
- Kogge-Stone is faster in some cases; fixed-shift fancy is faster in others

That repo is much more aggressive than this one in two dimensions:

1. **Move generation sophistication**
   - many slider implementations
   - custom precomputed tables
   - heavy compile-time switching

2. **Perft execution strategy**
   - broader GPU-side expansion machinery
   - transposition tables
   - more memory-management complexity

This repo should borrow the lessons, not the architecture.

## CPU vs GPU Feasibility by Technique

### Plain Ray Stepping

**CPU**
- simplest to maintain
- acceptable baseline
- usually not competitive with mature engines

**GPU**
- attractive for a first implementation because it avoids table pressure
- but branch divergence grows when different threads see different blocker patterns
- instruction count is higher than lookup-based approaches

**Verdict**
- good baseline
- not the likely end state if deep GPU perft becomes the goal

### Plain Magics

**CPU**
- very good
- probably the best next optimization after correctness

**GPU**
- feasible if tables live in device global or constant memory
- lookup latency matters more than on CPU
- divergence is lower than stepped rays because attack generation becomes more uniform
- table size is still manageable, but not free

**Verdict**
- feasible on GPU
- reasonable second-generation optimization
- simpler than fancy compressed schemes

### Fancy Magics

**CPU**
- often preferred over plain magics due to smaller tables

**GPU**
- feasible, but the memory hierarchy matters:
  - constant memory is excellent only when warp lanes read the same locations
  - sliding attacks usually do not satisfy that condition
  - read-only / texture-like cached global access may be better than constant memory
- indirect lookups can add latency
- compressed variants save bandwidth but may add extra operations

**Verdict**
- attractive once profiling proves slider lookup bandwidth matters
- not the first optimization to port into this repo

### Hyperbola Quintessence

**CPU**
- credible alternative to magics
- nice when table footprint must stay small

**GPU**
- feasible because it is arithmetic-heavy and avoids large tables
- but it depends on bit-twiddling sequences that may not beat a well-cached lookup on modern NVIDIA hardware
- worth benchmarking, not assuming

**Verdict**
- good experimental candidate for GPU
- especially interesting if table lookups become a bottleneck
- not as standard as magics, but more plausible on GPU than many CPU-centric engine authors assume

### Kogge-Stone / Fill Methods

**CPU**
- usually not the default in top engines for per-move slider attacks

**GPU**
- very plausible
- uniform shift/mask operations are warp-friendly
- no large lookup tables
- a natural fit when many threads perform the same attack primitive simultaneously

**Verdict**
- one of the strongest GPU-specific candidates
- explains why `perft_gpu` kept it alongside magics

## Recommended Optimization Order For This Repo

### Phase 1: Finish the Boring Wins

Before changing slider algorithms:

1. keep `Move` at 16 bits
2. keep `Board` trivially copyable
3. reduce redundant occupancy recomputation if profiling shows it matters
4. keep root/frontier batching large enough to hide GPU launch overhead
5. tune split depth before rewriting move generation

These changes are low risk and often worth more than a premature magic port.

### Phase 2: Replace Slider Ray Stepping

If profiling shows slider generation is the hot path, the order should be:

1. **Plain magics**
   - easiest to validate
   - closest to established engine practice
2. **Kogge-Stone prototype on GPU**
   - compare directly against magics in the CUDA kernel
3. **Fancy magics only if plain magics work and table traffic matters**
   - optimize memory footprint after the attack API is stable
4. **Hyperbola as an experiment, not a default assumption**
   - benchmark rather than debate it

## A Practical Attack API

Whichever slider backend we choose, the call site should stay stable.

Recommended shape:

- `rook_attacks(square, occupied)`
- `bishop_attacks(square, occupied)`
- `queen_attacks(square, occupied)`

Then non-slider move generation does not care whether the backend is:

- stepped rays
- plain magics
- fancy magics
- hyperbola
- Kogge-Stone-derived fill logic

This is the most important maintainability rule for future optimization work.

## GPU-Specific Constraints That Matter More Than CPU Advice

Popular CPU-engine advice does not transfer directly to CUDA.

### Warp Divergence

Legal move generation diverges naturally:

- different piece mixes
- different branch paths for promotions, castling, en passant
- different slider blocker depths

So the GPU strategy should prefer:

- uniform attack primitives
- fewer per-thread special cases
- large enough frontier batches that occupancy is high even with divergence

### Memory Hierarchy

On GPU, a smaller table is not automatically faster.

Questions to answer with profiling:

- do warp lanes read similar attack-table indices?
- does constant memory broadcast help or hurt?
- does compressed fancy indirection save enough bandwidth to beat extra instructions?
- does arithmetic-only attack generation avoid cache misses well enough to win?

### Recursion and Local State

This repo currently uses recursive device perft. It works, but deeper recursion increases:

- stack usage
- register pressure
- occupancy risk

Any movegen optimization that increases temporary state must be evaluated alongside:

- `cudaLimitStackSize`
- achieved occupancy
- spills to local memory

A faster attack routine that drops occupancy can still lose.

## Move Encoding Recommendations

### What to Keep

Keep moves as 16-bit values.

Reasons:

- enough bits for all current move semantics
- cheaper to copy and store than the previous 32-bit layout
- good fit for arrays in registers/local memory/shared memory
- still simple enough to decode cheaply on CPU and GPU

### What To Consider Adding

Optional packed fields, only if profiling justifies them:

- moving piece
- captured piece
- promotion kind in a compact enum

Why add them:

- can reduce repeated `piece_on()` queries during `make_move()`
- can simplify undo/make variants later if the project grows beyond perft

Why not add them yet:

- current code is simpler without them
- extra encoding complexity raises bug risk
- perft has no evaluation or move ordering pressure that requires rich move scores

## Board Representation Alternatives

`perft_gpu` uses a denser custom six-bitboard format with bitfields embedded in the pawn bitboards.

That saves bytes, but it also raises maintenance cost:

- harder to inspect
- harder to modify safely
- easier to break host/device aliasing assumptions

For this repo, the current explicit board layout is the right trade.

A board should only be compacted further if measurement shows transfer bandwidth or cache pressure is dominant.

## Transposition Tables

`perft_gpu` also invests heavily in transposition tables and multiple depth-specific hash tables.

That can be very effective for deep perft, but it is a separate project from move generation.

Do not mix these concerns in one refactor:

1. stabilize and optimize attack generation first
2. benchmark CPU-only and GPU-only node rates
3. only then consider transposition tables

Otherwise it becomes impossible to attribute wins or debug regressions.

## Recommended Validation Plan For Movegen Changes

Any switch from stepped rays to magics, hyperbola, or fill-based attacks must pass:

1. start position perft 1..N on CPU
2. tricky castling legality positions
3. en passant discovered-check positions
4. promotion positions, including capture-promotions
5. GPU equals CPU on the same frontier batch
6. split output sums exactly to total nodes

Add targeted tests for slider attacks specifically:

- empty board rook, bishop, queen attacks from center, edge, and corner
- blocker immediately adjacent
- multiple blockers on both sides
- mixed own-piece and enemy-piece blockers

The slider backend is where subtle off-by-one and wraparound bugs hide.

## Concrete Recommendation

For this repo:

1. keep the current split architecture
2. keep 16-bit moves
3. keep the readable board layout
4. treat stepped rays as the correctness baseline
5. make slider generation pluggable behind a small attack API
6. prototype **plain magics** first
7. benchmark **plain magics vs Kogge-Stone-style fills** in CUDA
8. only pursue fancy-magics compression if table traffic proves material
9. treat hyperbola as a benchmark candidate, not doctrine

That path keeps the code understandable while still moving toward the techniques strong chess programs actually use.

## Short Comparison Summary

### This repo now

- explicit, readable board layout
- compact 16-bit move struct
- precomputed non-slider attacks
- lookup-based slider generation on CPU and GPU
- CPU frontier expansion + GPU batch counting
- low complexity, high debuggability

### `/home/max/Github/perft_gpu`

- denser custom board packing
- 32-bit move struct with captured-piece field
- multiple slider backends: Kogge-Stone + several magic variants
- optional transposition tables
- more complex GPU tree-processing infrastructure
- higher peak optimization ceiling, much higher maintenance cost

### What to copy

- commitment to compact encoded moves
- pluggable slider backends
- benchmarking multiple slider techniques instead of assuming one winner

### What not to copy blindly

- macro-heavy compile-time configuration explosion
- tightly coupled perft + hash + allocator logic
- dense board packing before profiling proves the need
