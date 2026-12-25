#!/usr/bin/env python3
"""Run parts of a deep search on a rented machine and keep the checkpoint here.

    scripts/remote_run.py a "ssh -p 12345 root@1.2.3.4" --depth 16 --parts 0-12250

If the machine is lost, run the same job on the next one. The depth and parts
are remembered, and the search continues from the local checkpoint:

    scripts/remote_run.py a "ssh -p 23456 root@5.6.7.8"

A job keeps the commit it started with. Add --update to change to the newest one,
which must divide the search in the same way.

Ctrl-C only stops watching. Run the command again to reattach.
"""

from __future__ import annotations

import argparse
import fcntl
import gzip
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Environment variables of the image are missing in ssh commands.
SETUP = """
set -e
export PATH=/usr/local/cuda/bin:$PATH
cat > ~/{dir}.bundle
[ -x ~/{dir}/build/gpu-perft ] && exit 0
if ! command -v git >/dev/null || ! command -v cmake >/dev/null ||
   ! command -v g++ >/dev/null || ! command -v make >/dev/null; then
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git cmake g++ make >/dev/null
fi
[ -d ~/{dir}/.git ] || git clone -q -b {branch} ~/{dir}.bundle ~/{dir}
cd ~/{dir}
git checkout -q -B {branch} {commit}
command -v nvcc >/dev/null || {{ echo "no nvcc, use an nvidia/cuda devel image"; exit 1; }}
# Build for the GPUs of this machine, such as 120 for compute capability 12.0. If nvcc
# finds none itself, it builds for an old default without an error.
gpus=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | tr -d ' .' | sort -u) ||
  gpus=
case "$gpus" in
  "" | *[!0-9$'\n']*) echo "nvidia-smi finds no usable GPU: $gpus"; exit 1 ;;
esac
gpus=$(echo "$gpus" | paste -sd ';')
echo "building for compute capability $gpus"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DCMAKE_CUDA_ARCHITECTURES="$gpus" >/dev/null
cmake --build build -j
"""

# Prints running, exited <code> or absent. A process id may have been reused
# after a restart, so check what it belongs to.
STATE = """
cd ~/{dir} 2>/dev/null || {{ echo absent; exit 0; }}
if [ -f {job}.exit ]; then echo exited $(cat {job}.exit)
elif [ -f {job}.pid ] && tr '\\0' ' ' < /proc/$(cat {job}.pid)/cmdline 2>/dev/null |
     grep -q gpu-perft; then echo running
else echo absent; fi
"""

# Stops the search. Its finished parts are already in the checkpoint, except for
# those of the last few seconds.
STOP = """
cd ~/{dir} && pkill -P $(cat {job}.pid)
for i in $(seq 30); do kill -0 $(cat {job}.pid) 2>/dev/null || exit 0; sleep 1; done
echo "the search did not stop"; exit 1
"""

START = """
cd ~/{dir} && rm -f {job}.exit
setsid nohup sh -c {inner} > {job}.log 2>&1 < /dev/null &
echo $! > ~/{dir}/{job}.pid
"""


class ConnectionLost(Exception):
    pass


class Machine:
    def __init__(self, target: str, known_hosts: Path) -> None:
        words = shlex.split(target)
        if words and words[0] == "ssh":
            words = words[1:]
        # Port forwarding from the command that Vast shows is not needed.
        kept: list[str] = []
        skip = False
        for word in words:
            if skip:
                skip = False
            elif word == "-L":
                skip = True
            elif not word.startswith("-L"):
                kept.append(word)
        self.command = [
            "ssh",
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=15",
            "-o", "ServerAliveInterval=10",
            "-o", "ServerAliveCountMax=3",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", f"UserKnownHostsFile={known_hosts}",
            *kept,
        ]  # fmt: skip

    def run(self, script: str, data: bytes = b"", timeout: int = 120) -> bytes:
        try:
            result = subprocess.run(
                [*self.command, "bash -c " + shlex.quote(script)],
                input=data,
                capture_output=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as error:
            raise ConnectionLost("timed out") from error
        errors = result.stderr.decode(errors="replace").strip()
        if result.returncode == 255:
            raise ConnectionLost(errors)
        if result.returncode:
            output = result.stdout.decode(errors="replace").strip()
            sys.exit(f"remote command failed:\n{output}\n{errors}")
        return result.stdout


def finished_parts(content: bytes) -> dict[int, int]:
    """Checks a checkpoint the way gpu-perft does and returns its counts."""
    end = content.rfind(b"checksum ")
    digest = 0xCBF29CE484222325
    for byte in content[: max(end, 0)]:
        digest = (digest ^ byte) * 0x100000001B3 & 0xFFFFFFFFFFFFFFFF
    if end < 0 or content[end:] != b"checksum %d\n" % digest:
        raise ValueError("damaged checkpoint")
    parts = {}
    for line in content[:end].splitlines():
        words = line.split()
        if words[0] == b"part":
            parts[int(words[1])] = int(words[2])
    return parts


def write_durably(path: Path, content: bytes) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as file:
        file.write(content)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


class Job:
    def __init__(self, args: argparse.Namespace) -> None:
        self.name = args.job
        args.dir.mkdir(parents=True, exist_ok=True)
        # Two machines on one job would do the same work twice.
        self.lock = open(args.dir / f"{self.name}.lock", "w")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(f"job {self.name} is already being watched")
        self.checkpoint = args.dir / f"{self.name}.txt"

        settings = self.settings = args.dir / f"{self.name}.json"
        given = {"depth": args.depth, "parts": args.parts}
        if settings.exists():
            saved = json.loads(settings.read_text())
            for key, value in given.items():
                if value is not None and value != saved[key]:
                    sys.exit(f"job {self.name} has {key} {saved[key]}, not {value}")
        elif None in given.values():
            sys.exit("a new job needs --depth and --parts")
        else:
            saved = given
            saved["branch"] = args.branch
            ref = f"refs/heads/{args.branch}"
            saved["commit"] = git("rev-parse", "--verify", ref).decode().strip()
            write_durably(settings, json.dumps(saved).encode() + b"\n")
        self.depth, self.parts = saved["depth"], saved["parts"]
        # Every machine runs the version that the job started with.
        self.saved = saved
        self.use(saved["branch"], saved["commit"])
        first, _, last = self.parts.partition("-")
        self.range = range(int(first), int(last or first) + 1)
        self.done = (
            finished_parts(self.checkpoint.read_bytes())
            if self.checkpoint.exists()
            else {}
        )

    def use(self, branch: str, commit: str) -> None:
        self.branch, self.commit = branch, commit
        self.directory = f"gpu-perft-{commit[:12]}"

    def update(self, machine: Machine, state: str) -> bool:
        """Changes to the newest commit. False if the job already uses it."""
        ref = f"refs/heads/{self.branch}"
        commit = git("rev-parse", "--verify", ref).decode().strip()
        if commit == self.commit:
            return False
        if state == "running":
            print("stopping the search to update it")
            machine.run(self.fill(STOP))
        # Without this copy the new version would repeat the latest parts.
        self.pull(machine)
        self.saved["commit"] = commit
        write_durably(self.settings, json.dumps(self.saved).encode() + b"\n")
        self.use(self.branch, commit)
        return True

    def fill(self, script: str, **more: str) -> str:
        return script.format(dir=self.directory, job=self.name, **more)

    def finished(self) -> int:
        return sum(part in self.done for part in self.range)

    def pull(self, machine: Machine) -> bool:
        """Saves the remote checkpoint. False if the local one has more parts."""
        script = "cd ~/{dir} 2>/dev/null && [ -f {job}.txt ] && gzip -c {job}.txt; true"
        packed = machine.run(self.fill(script))
        if not packed:
            return not self.done
        try:
            content = gzip.decompress(packed)
            remote = finished_parts(content)
        except (ValueError, OSError, EOFError) as error:
            print(f"\nignored a bad copy of the checkpoint: {error}", file=sys.stderr)
            return False
        # Never replace results by a file that lacks some of them.
        if any(remote.get(part) != count for part, count in self.done.items()):
            return False
        if len(remote) > len(self.done) or not self.checkpoint.exists():
            write_durably(self.checkpoint, content)
            self.done = remote
        return True


def git(*args: str) -> bytes:
    result = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True)
    if result.returncode:
        sys.exit(f"git {args[0]} failed: {result.stderr.decode().strip()}")
    return result.stdout


def start(job: Job, machine: Machine) -> None:
    print(f"checking out {job.branch} at {job.commit[:12]} and building")
    # A bundle needs no access to GitHub from the machine.
    source = git("bundle", "create", "-", f"refs/heads/{job.branch}")
    setup = job.fill(SETUP, branch=job.branch, commit=job.commit)
    machine.run(setup, source, timeout=1800)
    if not job.pull(machine):
        print(f"sending the local checkpoint, {job.finished()} parts finished")
        machine.run(
            job.fill(
                "cd ~/{dir} && gzip -dc > {job}.new && mv {job}.new {job}.txt"
            ),
            gzip.compress(job.checkpoint.read_bytes()),
        )
    inner = (
        f"./build/gpu-perft --startpos --depth {job.depth} --gpus all --progress"
        f" --checkpoint {job.name}.txt --part-range {job.parts};"
        f" echo $? > {job.name}.exit"
    )
    machine.run(job.fill(START, inner=shlex.quote(inner)))


def watch(job: Job, machine: Machine, interval: int, patience: int) -> int:
    lost_at = None
    while True:
        try:
            # Read the state first, so that the last copy is complete.
            state = machine.run(job.fill(STATE)).decode().split()
            job.pull(machine)
            log = machine.run(
                job.fill("tail -n 2 ~/{dir}/{job}.log 2>/dev/null; true")
            ).decode(errors="replace")
            lost_at = None
        except ConnectionLost as error:
            now = time.monotonic()
            lost_at = lost_at or now
            print(f"no connection: {error}", file=sys.stderr)
            if now - lost_at > patience:
                return lost(job)
            time.sleep(min(interval, 15))
            continue
        print(
            f"{time.strftime('%H:%M:%S')} saved {job.finished()}/{len(job.range)}"
            f" parts\n{log.rstrip()}",
            flush=True,
        )
        if state[0] == "absent":
            print("the search is gone, the machine was probably restarted")
            return lost(job)
        if state[0] == "exited":
            if state[1:] != ["0"] or job.finished() < len(job.range):
                print("the search failed, see the output above", file=sys.stderr)
                return lost(job)
            print(f"finished, saved in {job.checkpoint}. Destroy the machine now.")
            return 0
        time.sleep(interval)


def lost(job: Job) -> int:
    print(
        f"{job.finished()}/{len(job.range)} parts are saved in {job.checkpoint}.\n"
        f'Continue with: scripts/remote_run.py {job.name} "ssh -p PORT root@HOST"'
    )
    return 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("job", help="name of the job and its local files")
    parser.add_argument("ssh", help="the quoted ssh command of the machine")
    parser.add_argument("--depth", type=int)
    parser.add_argument("--parts", help="first and last part, such as 0-12250")
    parser.add_argument("--branch", default="main", help="for new jobs, main by default")
    parser.add_argument(
        "--update",
        action="store_true",
        help="stop the search and continue it with the newest commit",
    )
    parser.add_argument("--dir", type=Path, default=ROOT / "runs")
    parser.add_argument(
        "--interval", type=int, default=30, help="seconds between copies"
    )
    parser.add_argument(
        "--patience", type=int, default=300, help="seconds to try to reconnect"
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", args.job):
        parser.error("the job name may contain letters, digits, _ and -")
    if args.parts and not re.fullmatch(r"\d+(-\d+)?", args.parts):
        parser.error("--parts expects two part numbers, such as 0-12250")
    return args


def main() -> int:
    args = parse_args()
    job = Job(args)
    machine = Machine(args.ssh, (args.dir / "known_hosts").resolve())
    try:
        state = machine.run(job.fill(STATE)).decode().split()
        if args.update and job.update(machine, state[0]):
            state = ["absent"]
        if state[0] == "running":
            print("the search is already running, reattaching")
        elif job.finished() == len(job.range):
            print(f"all parts are already finished in {job.checkpoint}")
            return 0
        else:
            start(job, machine)
    except ConnectionLost as error:
        sys.exit(f"cannot connect: {error}")
    return watch(job, machine, args.interval, args.patience)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nstopped watching, the search continues on the machine")
        sys.exit(130)
