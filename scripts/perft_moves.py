#!/usr/bin/env python3

from __future__ import annotations

import argparse

from perft_tools import apply_move_path, run_split


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare exact split perft move lists at a single position."
    )
    parser.add_argument("fen", help="FEN to debug")
    parser.add_argument(
        "moves",
        nargs="*",
        help="Optional UCI move path to apply before comparing the position",
    )
    parser.add_argument("--depth", type=int, default=1, help="Perft depth to compare (default: 1)")
    parser.add_argument(
        "--ref-bin",
        default="./perft/perft",
        help="Reference perft binary path (default: ./perft/perft)",
    )
    parser.add_argument(
        "--gpu-bin",
        default="./build/gpu-perft",
        help="gpu-perft binary path (default: ./build/gpu-perft)",
    )
    parser.add_argument(
        "--no-build",
        action="store_true",
        help="Ignored for compatibility with perft_debug.py",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    fen = apply_move_path(args.ref_bin, args.fen, args.moves) if args.moves else args.fen

    ref_split = run_split(args.ref_bin, fen, args.depth)
    gpu_split = run_split(args.gpu_bin, fen, args.depth, ["--cpu"], split_flag=True)

    ref_map = dict(ref_split.moves)
    gpu_map = dict(gpu_split.moves)
    ref_moves = [move for move, _ in ref_split.moves]
    gpu_moves = [move for move, _ in gpu_split.moves]

    missing = [move for move in ref_moves if move not in gpu_map]
    extra = [move for move in gpu_moves if move not in ref_map]
    differing = [move for move in ref_moves if move in gpu_map and ref_map[move] != gpu_map[move]]

    print(f"fen: {fen}")
    print(f"depth: {args.depth}")
    if args.moves:
        print(f"path: {' '.join(args.moves)}")

    if not missing and not extra and not differing:
        print("No mismatch found.")
        return 0

    print("Mismatch found:")
    if missing:
        print(f"  missing: {' '.join(missing)}")
    if extra:
        print(f"  extra: {' '.join(extra)}")
    if differing:
        print(f"  differing: {' '.join(differing)}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
