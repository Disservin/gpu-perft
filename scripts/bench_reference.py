"""Time complete searches at the reference RTX 4090 positions."""
import argparse
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter

from perft_tools import format_rate, parse_rate

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "start8": (["--startpos"], 8, 84_998_978_956),
    "start9": (["--startpos"], 9, 2_439_530_234_167),
    "start10": (["--startpos"], 10, 69_352_859_712_417),
    "kiwi7": (["--fen", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"], 7, 374_190_009_323),
    # JetChess depth-10 divide for this FEN: https://www.talkchess.com/forum/viewtopic.php?t=45099
    "pos3": (["--fen", "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"], 10, 860_322_602_309),
}
MODES = {"batch": [], "leaf": ["--leaf-tt"], "off": ["--no-cache"], "boards": ["--no-cache", "--materialize"]}


def measure(binary, case, mode):
    position, depth, expected = CASES[case]
    command = [binary, *position, "--depth", str(depth), *MODES[mode]]
    start = perf_counter()
    output = subprocess.check_output(command, text=True)
    wall = perf_counter() - start
    fields = dict(line.split(": ", 1) for line in output.splitlines() if ": " in line)
    if int(fields["nodes"]) != expected:
        raise RuntimeError(f"Bad count for {case} {mode}, expected {expected}\n{output}")
    rate = parse_rate(fields["nps"])
    print(f"{case:8} {mode:6} {format_rate(rate):>13}  search {fields['time']}  wall {wall:.3f} s", flush=True)
    return rate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=["start8", "start9"])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["batch", "leaf"])
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--binary", type=Path, default=ROOT / "build" / "gpu-perft")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    for case in args.cases:
        samples = {mode: [] for mode in args.modes}
        for trial in range(args.runs):
            offset = trial % len(args.modes)
            for mode in args.modes[offset:] + args.modes[:offset]:
                samples[mode].append(measure(args.binary, case, mode))
        for mode, rates in samples.items():
            print(f"{case:8} {mode:6} median {format_rate(median(rates))}")


if __name__ == "__main__":
    main()
