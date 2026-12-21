from __future__ import annotations

import dataclasses
import re
import subprocess


MOVE_LINE_RE = re.compile(r"^([a-h][1-8][a-h][1-8][qrbn]?):\s+(\d+)$")


@dataclasses.dataclass(frozen=True)
class SplitResult:
    moves: list[tuple[str, int]]
    stdout: str


def run_command(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=True, text=True, capture_output=True)


def parse_split_moves(stdout: str) -> list[tuple[str, int]]:
    moves: list[tuple[str, int]] = []
    for line in stdout.splitlines():
        match = MOVE_LINE_RE.match(line.strip())
        if match:
            moves.append((match.group(1), int(match.group(2))))
    return moves


def run_split(
    binary: str,
    fen: str,
    depth: int,
    extra_args: list[str] | None = None,
    split_flag: bool = False,
) -> SplitResult:
    cmd = [binary, "--fen", fen, "--depth", str(depth)]
    if split_flag:
        cmd.append("--split")
    if extra_args:
        cmd.extend(extra_args)

    result = run_command(cmd)
    return SplitResult(moves=parse_split_moves(result.stdout), stdout=result.stdout)


def run_move(binary: str, fen: str, move: str) -> str:
    result = run_command([binary, "--fen", fen, "--move", move])
    child_fen = result.stdout.strip().splitlines()[0].strip()
    if not child_fen:
        raise RuntimeError(f"{binary} returned an empty FEN for move {move}")
    return child_fen


def apply_move_path(binary: str, fen: str, moves: list[str]) -> str:
    current = fen
    for move in moves:
        current = run_move(binary, current, move)
    return current


def find_first_mismatch(
    ref_moves: list[tuple[str, int]], gpu_moves: list[tuple[str, int]]
) -> tuple[str | None, int | None, int | None, str]:
    gpu_map = dict(gpu_moves)
    ref_map = dict(ref_moves)

    for move, ref_nodes in ref_moves:
        gpu_nodes = gpu_map.get(move)
        if gpu_nodes is None:
            return move, ref_nodes, None, "missing in gpu output"
        if gpu_nodes != ref_nodes:
            return move, ref_nodes, gpu_nodes, "node count differs"

    for move, gpu_nodes in gpu_moves:
        if move not in ref_map:
            return move, None, gpu_nodes, "extra move in gpu output"

    return None, None, None, ""


RATE_UNITS = {"mnps": 1e6, "bnps": 1e9, "tnps": 1e12}


def parse_rate(text: str) -> float:
    """Convert a rate printed by gpu-perft, such as "1.799 tnps", to nodes/s."""
    value, unit = text.split()
    return float(value) * RATE_UNITS[unit]


def format_rate(nps: float) -> str:
    unit = "tnps" if nps >= 1e12 else "bnps" if nps >= 1e9 else "mnps"
    return f"{nps / RATE_UNITS[unit]:.3f} {unit}"
