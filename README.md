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

If your GPU build hits recursion-stack issues, raise the device stack size:

```bash
./build/gpu-perft --startpos --depth 6 --stack-size 65536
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

Tune the CPU-to-GPU handoff depth:

```bash
./build/gpu-perft --startpos --depth 7 --split-depth 3 --threads 256
```

The default GPU split depth is `4`, which keeps the recursive device tail shallower.

## Notes

- The initial version optimizes for correctness and a clean GPU pipeline rather than maximum absolute speed.
- The implementation guide is in `docs/IMPLEMENTATION_GUIDE.md`.
- The old `/home/max/Github/perft_gpu` project was used only as reference material, not copied directly.
