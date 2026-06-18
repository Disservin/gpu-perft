#!/usr/bin/env python3

from __future__ import annotations

import argparse
import dataclasses
import re
import sys
from pathlib import Path

from perft_tools import run_command


DEPTH_TAG_RE = re.compile(r";\s*D(\d+)\s+(\d+)")


@dataclasses.dataclass(frozen=True)
class EpdCase:
    fen: str
    expected: dict[int, int]


@dataclasses.dataclass(frozen=True)
class Failure:
    line_no: int
    fen: str
    depth: int
    expected: int
    actual: int | None
    error: str | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify gpu-perft against perft tags in a standard.epd file."
    )
    parser.add_argument(
        "epd",
        nargs="?",
        default="perft/standard.epd",
        help="EPD file path (default: perft/standard.epd)",
    )
    parser.add_argument(
        "--bin",
        default="./build/gpu-perft",
        help="gpu-perft binary path (default: ./build/gpu-perft)",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Run gpu-perft in --cpu mode instead of the GPU path",
    )
    parser.add_argument(
        "--depths",
        default="1,2,3,4,5,6",
        help="Comma-separated depth list to verify (default: 1,2,3,4,5,6)",
    )
    return parser.parse_args()


def load_cases(path: Path) -> list[tuple[int, EpdCase]]:
    cases: list[tuple[int, EpdCase]] = []
    for idx, raw_line in enumerate(path.read_text().splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        fen_part, *tag_parts = line.split(";")
        fen = fen_part.strip()
        expected: dict[int, int] = {}
        for tag in tag_parts:
            match = DEPTH_TAG_RE.search(";" + tag)
            if match:
                expected[int(match.group(1))] = int(match.group(2))
        if expected:
            cases.append((idx, EpdCase(fen=fen, expected=expected)))
    return cases


def run_perft(binary: str, fen: str, depth: int, use_cpu: bool) -> int:
    cmd = [binary, "--fen", fen, "--depth", str(depth)]
    if use_cpu:
        cmd.append("--cpu")
    result = run_command(cmd)
    for line in result.stdout.splitlines():
        if line.startswith("nodes:") or line.startswith("Nodes:"):
            return int(line.split(":", 1)[1].strip())
    raise RuntimeError(f"Could not parse node count from output:\n{result.stdout}")


def render_progress(completed: int, total: int) -> None:
    width = 30
    filled = width if total == 0 else (completed * width) // total
    bar = "#" * filled + "-" * (width - filled)
    print(f"\r[{bar}] {completed}/{total}", end="", file=sys.stderr, flush=True)


def main() -> int:
    args = parse_args()
    path = Path(args.epd)
    cases = load_cases(path)
    depths = {int(value) for value in args.depths.split(",") if value.strip()}
    total_checks = sum(1 for _, case in cases for depth in depths if depth in case.expected)
    completed_checks = 0

    failures: list[Failure] = []
    render_progress(completed_checks, total_checks)
    for line_no, case in cases:
        for depth in sorted(depths):
            if depth not in case.expected:
                continue
            expected = case.expected[depth]
            try:
                actual = run_perft(args.bin, case.fen, depth, args.cpu)
            except Exception as exc:  # noqa: BLE001
                failures.append(Failure(line_no, case.fen, depth, expected, None, str(exc)))
                completed_checks += 1
                render_progress(completed_checks, total_checks)
                continue
            if actual != expected:
                failures.append(Failure(line_no, case.fen, depth, expected, actual, None))
            completed_checks += 1
            render_progress(completed_checks, total_checks)

    if total_checks:
        print(file=sys.stderr)

    if not failures:
        print(f"OK: {len(cases)} positions verified from {path}")
        return 0

    print(f"FAIL: {len(failures)} mismatches found in {path}")
    for failure in failures:
        print(f"line {failure.line_no} depth {failure.depth}")
        print(f"  fen: {failure.fen}")
        print(f"  expected: {failure.expected}")
        if failure.actual is None:
            print(f"  error: {failure.error}")
        else:
            print(f"  actual: {failure.actual}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
