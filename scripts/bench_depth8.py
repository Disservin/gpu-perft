"""Compare complete depth-eight CLI runs, rotating order to reduce clock bias."""
from pathlib import Path
from statistics import median
import subprocess

from perft_tools import format_rate, parse_rate

binary = Path(__file__).resolve().parents[1] / "build" / "gpu-perft"
variants = [(), ("--no-packed",), ("--large-frontier",), ("--no-packed", "--large-frontier")]
samples = {args: [] for args in variants}

for trial in range(5):
    offset = trial % len(variants)
    for args in variants[offset:] + variants[:offset]:
        output = subprocess.check_output(
            [binary, "--startpos", "--depth", "8", *args], text=True
        )
        fields = dict(line.split(": ", 1) for line in output.splitlines() if ": " in line)
        if int(fields["nodes"]) != 84_998_978_956:
            raise RuntimeError(f"Incorrect result for {args}\n{output}")
        if trial:  # Exclude one warmup per variant.
            samples[args].append(parse_rate(fields["nps"]))

for args, rates in samples.items():
    label = " ".join(args) or "default (packed)"
    print(f"{label:28} {format_rate(median(rates)):>13} median  [{format_rate(min(rates))}, {format_rate(max(rates))}]")
