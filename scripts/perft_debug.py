#!/usr/bin/env python3

from __future__ import annotations

import argparse
import dataclasses
import sys

from perft_tools import find_first_mismatch, run_move, run_split, run_command


@dataclasses.dataclass(frozen=True)
class Mismatch:
    path: tuple[str, ...]
    fen: str
    depth: int
    move: str
    ref_nodes: int | None
    gpu_nodes: int | None
    reason: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare ./perft/perft against ./build/gpu-perft split perft output."
    )
    parser.add_argument("fen", help="FEN to debug")
    parser.add_argument("depth", type=int, help="Perft depth")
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
        "--build-dir",
        default="build",
        help="CMake build directory (default: build)",
    )
    parser.add_argument(
        "--no-build",
        action="store_true",
        help="Skip cmake --build before running gpu-perft",
    )
    return parser.parse_args()


def debug_position(
    ref_bin: str,
    gpu_bin: str,
    fen: str,
    depth: int,
    path: tuple[str, ...] = (),
) -> Mismatch | None:
    ref_split = run_split(ref_bin, fen, depth)
    gpu_split = run_split(gpu_bin, fen, depth, ["--cpu"], split_flag=True)

    move, ref_nodes, gpu_nodes, reason = find_first_mismatch(ref_split.moves, gpu_split.moves)
    if move is None:
        return None

    if ref_nodes is None or gpu_nodes is None or depth == 1:
        return Mismatch(path=path, fen=fen, depth=depth, move=move, ref_nodes=ref_nodes, gpu_nodes=gpu_nodes, reason=reason)

    child_fen = run_move(ref_bin, fen, move)
    return debug_position(ref_bin, gpu_bin, child_fen, depth - 1, path + (move,))


def main() -> int:
    args = parse_args()

    if not args.no_build:
        run_command(["cmake", "--build", args.build_dir, "-j"])

    mismatch = debug_position(args.ref_bin, args.gpu_bin, args.fen, args.depth)
    if mismatch is None:
        print("No mismatch found.")
        return 0

    path = " ".join(mismatch.path)
    print("Mismatch found:")
    print(f"  path: {path if path else '<root>'}")
    print(f"  fen: {mismatch.fen}")
    print(f"  depth: {mismatch.depth}")
    print(f"  move: {mismatch.move}")
    print(f"  reason: {mismatch.reason}")
    print(f"  reference: {mismatch.ref_nodes}")
    print(f"  gpu: {mismatch.gpu_nodes}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
