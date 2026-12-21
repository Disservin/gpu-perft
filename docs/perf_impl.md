# Performance Implementation Plan

## Goal

Close the large no-TT performance gap between this repo and `/home/max/Github/perft_gpu_2026` without adding transposition-table work to the critical path.

Reference benchmark:

```text
/home/max/Github/perft_gpu_2026:
./build/perft_gpu "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" 9 -nott
Perft(09): 2439530234167, time: 2.78922 seconds, nps: 874627362331

this repo:
./build/gpu-perft --startpos --depth 7
nodes: 3195901860
time: 0.343 s
nps: 9326527926.179
```

The gap is not mainly about TT support. Their no-TT path is already a much more GPU-native design.

## Biggest Differences

### 1. GPU execution model

`perft_gpu_2026` uses host-driven BFS with specialized kernels per level.

- `/home/max/Github/perft_gpu_2026/perft_kernels.cu:620`
- `/home/max/Github/perft_gpu_2026/perft_kernels.cu:680`

This repo uses one thread per board and recursive device perft.

- `/home/max/Github/gpu-perft/src/gpu_perft.cu:20`
- `/home/max/Github/gpu-perft/src/gpu_perft.cu:46`

Impact: our current path suffers from severe subtree-size divergence. Their path keeps work flattened and parallel.

### 2. Frontier construction

`perft_gpu_2026` expands frontiers on the GPU level by level.

- `/home/max/Github/perft_gpu_2026/perft_kernels.cu:785`
- `/home/max/Github/perft_gpu_2026/perft_kernels.cu:824`

This repo builds a CPU frontier at `split_depth` and uploads boards.

- `/home/max/Github/gpu-perft/src/perft.cpp:110`
- `/home/max/Github/gpu-perft/src/perft.cpp:112`

Impact: extra CPU work, extra host memory traffic, and extra PCIe transfers before the GPU can do useful work.

### 3. Leaf handling

`perft_gpu_2026` has a fused 2-level leaf kernel.

- `/home/max/Github/perft_gpu_2026/perft_kernels.cu:399`

This repo recurses normally all the way down.

- `/home/max/Github/gpu-perft/src/gpu_perft.cu:20`

Impact: they avoid materializing the worst frontier and keep sibling work local in registers and local arrays.

### 4. Data layout

`perft_gpu_2026` uses a compact board plus separate game state.

- `/home/max/Github/perft_gpu_2026/chess.h:72`
- `/home/max/Github/perft_gpu_2026/chess.h:81`

This repo uses a larger `Board` object with full piece arrays, occupancies, side to move, clocks, and EP state.

- `/home/max/Github/gpu-perft/src/chess_types.hpp:187`

Impact: our per-node copies and memory traffic are much heavier.

### 5. Load balancing and irregular expansion

`perft_gpu_2026` explicitly handles irregular branching with scan plus merge-path interval expansion.

- `/home/max/Github/perft_gpu_2026/perft_kernels.cu:72`
- `/home/max/Github/perft_gpu_2026/perft_kernels.cu:103`

This repo has no equivalent balancing stage because each thread owns a whole subtree.

Impact: they distribute chess branching across CTAs much more evenly.

### 6. Memory management

`perft_gpu_2026` preallocates a large GPU arena and uses a bump allocator.

- `/home/max/Github/perft_gpu_2026/launcher.cu:21`
- `/home/max/Github/perft_gpu_2026/perft_kernels.cu:174`

This repo allocates and frees per batch.

- `/home/max/Github/gpu-perft/src/gpu_perft.cu:123`
- `/home/max/Github/gpu-perft/src/gpu_perft.cu:140`

Impact: allocator overhead is smaller than the architectural gap, but still worth fixing before deeper GPU launches.

### 7. Launch-depth strategy

`perft_gpu_2026` estimates launch depth from branching factor and memory budget and commonly runs much deeper.

- `/home/max/Github/perft_gpu_2026/launcher.cu:533`

This repo uses fixed defaults.

- `/home/max/Github/gpu-perft/src/chess_types.hpp:208`
- `/home/max/Github/gpu-perft/src/perft.cpp:110`

Impact: our GPU takes over too late and works on shallower tails.

### 8. Kernel and build tuning

`perft_gpu_2026` uses tuned block sizes, launch bounds, register-pressure controls, and disables separable compilation.

- `/home/max/Github/perft_gpu_2026/switches.h:8`
- `/home/max/Github/perft_gpu_2026/perft_kernels.cu:201`
- `/home/max/Github/perft_gpu_2026/CMakeLists.txt:28`

This repo uses a simpler launch and enables separable compilation.

- `/home/max/Github/gpu-perft/src/gpu_perft.cu:132`
- `/home/max/Github/gpu-perft/CMakeLists.txt:26`

Impact: this is probably secondary to architecture, but still part of the gap.

## Main Conclusion

The biggest speed difference is architectural, not TT-related.

`perft_gpu_2026` is already a GPU BFS engine even with `-nott`.
This repo is still primarily a CPU-frontier-builder plus GPU recursive subtree counter.

That means the highest-value work is:

1. flatten the GPU work into BFS stages
2. stop materializing large frontiers on the CPU
3. handle the final 2 plies with a fused leaf kernel
4. move to a compact GPU-oriented board/state layout

## Implementation Checklist

Use this as the tracked migration list.

- [ ] Replace recursive GPU perft with a host-driven BFS execution path.
- [ ] Keep the current recursive CUDA path available temporarily as a correctness reference.
- [ ] Define a compact GPU board representation separate from the current host `Board`.
- [ ] Split GPU position storage into separate arrays for board payload and game state.
- [ ] Move frontier expansion fully onto the GPU after root setup.
- [ ] Implement the BFS core phase: make move and count children.
- [ ] Implement the BFS core phase: prefix scan of child counts.
- [ ] Implement the BFS core phase: parent-to-child index expansion.
- [ ] Implement the BFS core phase: move generation for the next frontier.
- [ ] Add a fused 2-level leaf kernel for the no-TT path.
- [ ] Add a preallocated GPU arena.
- [ ] Add a simple bump allocator for BFS buffers.
- [ ] Replace fixed `split_depth` defaults with a memory-based launch-depth heuristic.
- [ ] Add OOM-aware launch-depth fallback for the BFS path.
- [ ] Convert hot-path GPU buffers away from full `Board` copies.
- [ ] Benchmark `CUDA_SEPARABLE_COMPILATION OFF` for the performance path.
- [ ] Benchmark block sizes above 256 for the BFS kernels.
- [ ] Benchmark `__launch_bounds__` and register caps only after the BFS path exists.
- [ ] Revisit movegen micro-optimizations only after the BFS pipeline is stable.

## Suggested Order

1. Build the BFS execution path.
2. Add the fused 2-level leaf.
3. Introduce the compact GPU board/state layout.
4. Add the arena allocator and deeper launch depth.
5. Tune kernel configuration and build flags.
6. Revisit move generation micro-optimizations.

## Progress Notes

- Current status: analysis complete, first BFS slice landed.
- Implemented: unsplit perft now uses a host-driven GPU BFS tail after the existing CPU `split_depth` frontier build.
- Implemented: the BFS tail now uses a dedicated fused 2-level leaf kernel for remaining depth 2 and a specialized leaf-count kernel for remaining depth 1.
- Implemented: the BFS frontier now stores a compact GPU payload plus separate game-state array, with side-to-move tracked per BFS level instead of per node.
- Implemented: the BFS path now reuses frontier buffers and allocates per-level scratch from a reusable GPU arena instead of doing repeated per-level `cudaMalloc` and `cudaFree` calls.
- Implemented: the unsplit GPU performance path now starts BFS directly from the root board on the GPU instead of building a CPU frontier first.
- Implemented: frontier materialization now uses child-indexed expansion with a GPU-built child-to-parent mapping from prefix sums instead of one thread expanding a whole parent move list.
- Implemented: the unsplit path now has a separate GPU launch-depth control, including `--launch-depth <n>` and an automatic launch-depth estimator that chooses a CPU-prefix plus GPU-tail split.
- Implemented: each BFS frontier now stages its flat move buffer once on the GPU before child materialization, so child threads no longer regenerate full parent move lists just to select one move.
- Implemented: child-to-parent mapping has been refactored from per-child binary search to direct interval expansion, though the current simple interval-fill kernel is not yet the balanced merge-path style used by the reference implementation.
- Implemented: staged move generation now uses a block-cooperative shared-memory buffer when a CTA's move volume fits, followed by a cooperative copy to global memory. Large blocks still fall back to direct global writes.
- Implemented: child-to-parent mapping now has a partitioned merge-path style expansion kernel, replacing the earlier simple interval-fill pass. On the tested shallow runs this is correctness-preserving but not yet a speed win.
- Not implemented yet: split-perft BFS path.
- Validation: start position matches CPU at depths 5 and 6.
- Performance status: correctness is holding. Direct root-on-GPU BFS and staged move buffering both gave modest speedups. The later interval-expansion refinements, including the current merge-path style parent mapping, have not improved the tested shallow runs. The current path is still far from the reference implementation.
- Non-goal for this plan: TT integration.
