# GPU Perft Report

## Overview

This project computes chess `perft` counts using a hybrid CPU/GPU design. The core idea is:

- use the CPU to decide how deep to split the tree
- use the GPU to expand and count large batches of nodes in parallel
- use bitboards for compact board state and fast move generation
- use transposition tables to avoid re-searching repeated positions

The code paths are split mainly across `perft.cu`, `launcher.h`, `perft_bb.h`, and `MoveGeneratorBitboard.h`.

## What Perft Means

`perft(depth)` is the number of legal leaf nodes reachable in exactly `depth` plies from a position.

This is not a search. It is a correctness and performance benchmark for move generation.

## High-Level Algorithm

The implementation uses a mixed strategy:

1. The CPU explores the tree until a chosen `launchDepth`.
2. Once a frontier of positions is large enough, the GPU takes over.
3. The GPU generates moves level by level in breadth-first style.
4. At the last level, it counts leaf moves and atomically accumulates totals.
5. When transposition tables are enabled, repeated subtrees are skipped and cached counts are reused.

The main entry point is `perftLauncher()` in `launcher.h`.

## Control Flow

### Startup

`main()` in `perft.cu`:

- parses the FEN and requested depth
- initializes each GPU
- allocates preallocated device memory for each GPU
- initializes `MoveGeneratorBitboard`
- chooses a launch depth estimate with `estimateLaunchDepth()`
- calls `perftLauncher()` for each depth

### Launch Selection

`perftLauncher()` decides whether to:

- run the recursive CPU/GPU split path (`dividedPerft()`), or
- run the simpler single-GPU path when transposition tables are disabled

In the default configuration, `dividedPerft()` is used and the work is split across multiple GPU worker threads.

## Core GPU Perft Algorithm

The main GPU routine is `perft_bb_gpu_simple()` in `perft_bb.h`.

It performs a breadth-first expansion of the tree inside one kernel invocation using device-side allocations from a preallocated buffer.

### Why breadth-first

Breadth-first expansion lets the GPU process many sibling nodes in parallel. That fits the GPU execution model better than recursive depth-first traversal.

### Kernel phases

For each depth level, the GPU does roughly this:

1. Hold the current frontier of boards.
2. Generate one move per frontier edge.
3. Make those moves and count child moves.
4. Prefix-sum the child counts.
5. Expand parent indices to child indices.
6. Generate the child move lists.
7. Repeat until the final ply.

The implementation uses ModernGPU primitives:

- `mgpu::ScanD(...)` for exclusive scans of move counts
- `mgpu::IntervalExpandDGenValues(...)` to map each child position back to its parent index

These are the key operations that turn irregular chess branching into contiguous arrays.

## Detailed GPU Pipeline

### 1. Root move generation

`perft_bb_gpu_simple()` starts by counting legal moves from the root position:

- `countMoves(pos, color)` counts the legal root moves
- `generateMoves(pos, color, childMoves)` writes the root move list

This creates the first frontier.

### 2. Per-level expansion

For each intermediate level:

- `makemove_and_count_moves_single_level(...)` makes each move and counts replies
- the resulting counts are scanned to compute offsets
- `generate_moves_single_level(...)` fills the move buffer for the next level

The `moveCounts` array is used as an exclusive scan result so every node knows where its children live in the flat move buffer.

### 3. Final counting

At the last level:

- `makeMove_and_perft_single_level_indices(...)` makes the final move
- it counts legal replies with `countMoves(...)`
- it uses `atomicAdd()` to add counts to the global perft total

This is the leaf-counting phase.

## Recursive GPU/CPU Split

There is also a recursive device launcher path in `perft_bb_driver_gpu()` and `perft_bb_gpu_recursive_launcher()`.

This path:

- recurses serially on the GPU until it reaches `launchDepth`
- then switches into `perft_bb_gpu_simple()` for batch processing

This hybrid design reduces kernel-launch overhead while still keeping most of the expensive work parallel.

## How Move Generation Works

Move generation lives in `MoveGeneratorBitboard.h`.

It is a bitboard-based legal move generator that is callable from both CPU and GPU code.

### Board representation

The important state type is `HexaBitBoardPosition` in `chess.h`.

It stores:

- `whitePieces`
- `pawns`
- `knights`
- `bishopQueens`
- `rookQueens`
- `kings`
- packed state bits for `chance`, castling rights, en passant, and half-move counter

This is compact and GPU-friendly: most legality tests become bitwise operations.

### Piece encoding

The code uses shared bitboards for multiple piece classes:

- bishops and queens share `bishopQueens`
- rooks and queens share `rookQueens`
- pawns are stored in `pawns`

The color is derived from `whitePieces`.

This means a square is classified by intersecting the relevant bitboards.

### Main entry points

The main generator functions are:

- `generateMoves(pos, genMoves)`
- `countMoves(pos)`
- `generateBoards(pos, childBoards)`
- `makeMove(pos, move, chance, updateHash)`
- `computeZobristKey128b(pos)`

There are template-specialized versions for white/black to reduce branching.

## Move Generation Logic

### Step 1: derive occupancy

Each call builds these masks:

- `allPawns`
- `allPieces`
- `myPieces`
- `enemyPieces`

It also computes:

- enemy bishops and rooks
- my king square
- pinned pieces
- threatened squares

### Step 2: legality filtering

If the king is in check, the code calls `generateMovesOutOfCheck()` or `countMovesOutOfCheck()`.

That path only allows:

- king escapes
- captures of the checking piece
- blocking moves when the attacker is sliding

If there are multiple attackers, only king moves remain legal.

### Step 3: normal move generation

If not in check, the generator emits:

- king moves
- knight moves
- bishop/queen moves
- rook/queen moves
- pawn pushes and captures
- en passant
- castling

Pinned pieces are restricted to moves along the pin line.

### Step 4: sliding attacks

Sliding pieces use attack functions like:

- `bishopAttacks(...)`
- `rookAttacks(...)`

These are implemented with magic bitboards or Kogge-Stone style filling depending on compile flags.

The attack sets are computed from occupancy masks, so they are constant-time table lookups or fast bitwise propagation instead of per-square loops.

### Step 5: counting vs emitting

`generateMoves()` writes concrete `CMove` objects.

`countMoves()` repeats the same legality logic but only increments counters.

This avoids memory traffic when only the number of moves is needed.

## Important Data Structures

### `HexaBitBoardPosition`

This is the main board state object.

It is 48 bytes and includes:

- one color bitboard
- four piece bitboards plus pawns
- packed flags for side, castling, en passant

### `CMove`

This is a compact 16-bit move encoding:

- 6 bits from-square
- 6 bits to-square
- 4 bits move flags

This is used heavily on the GPU because it is cheap to store and pass around.

### `HashKey128b`

This is the 128-bit Zobrist key used for transposition caching.

It is updated incrementally inside `makeMove(...)` and also recomputed in `computeZobristKey128b(...)`.

### `TTInfo128b`

This bundles the transposition table resources for each depth:

- device-side hash table pointer
- host-side mapped pointer
- index and hash masks
- shallow/deep table mode flags

### `sharedMemAllocs`

This union is a scratch allocator layout used by some kernels.

It contains temporary arrays for:

- per-thread move counts
- current level boards
- hashes
- perft counters
- parent/child mappings

### Preallocated device buffer

The GPU allocates temporary memory from a fixed pool via `deviceMalloc()`.

That pool is stored in `preAllocatedBufferHost[gpu]` and exposed to device code through `preAllocatedBuffer`.

This avoids repeated device allocations during tree expansion.

## Hashing and Transposition Tables

The perft engine uses hash tables heavily.

### Zobrist hashing

Each position is hashed from:

- side to move
- castling rights
- en passant target
- piece-square occupancy

`makeMove()` updates the hash incrementally by XORing out old features and XORing in new ones.

### Table usage

There are separate tables for different depths and memory regimes.

Two forms are used:

- shallow entries where the perft value fits in smaller storage
- deep entries where the perft value needs 64 bits

The kernels check the TT before expanding a node, and on a hit they add the cached count directly and mark the position as invalid for further expansion.

## Why This Works Well on GPUs

The design maps well to GPU hardware because:

- each frontier node can be processed independently
- move generation is mostly bitwise arithmetic
- the tree is flattened into arrays, not pointer-heavy linked nodes
- scans and interval expansion turn irregular branching into contiguous work
- atomics are only used for accumulation, not for every structural operation

The main performance bottlenecks are memory usage, divergence from legal-move logic, and TT lookup traffic.

## Summary

This engine is a bitboard-based, hybrid CPU/GPU chess perft implementation.

At a high level, it:

- generates legal chess moves with `MoveGeneratorBitboard`
- flattens the perft tree into batch-oriented GPU work
- uses scans to manage variable branching factors
- uses Zobrist hash tables to prune repeated subtrees
- accumulates the final count with atomic adds

The result is a GPU perft pipeline that is optimized for large batches of legal move expansion rather than recursive search.
