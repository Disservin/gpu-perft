#!/usr/bin/env python3
"""Run the slices of the depth 16 search on rented Vast.ai machines.

    scripts/vast_run.py --max-price 0.35 --dry-run
    scripts/vast_run.py --max-price 0.35 --max-instances 4

Rents interruptible RTX 5090 machines for at most the given dollars per GPU and
hour, including storage, and runs one unfinished slice on each with remote_run.py.
Lost machines are replaced, and the slice continues from its local checkpoint.
If nothing is cheap enough, the script waits.

Ctrl-C saves the checkpoints and destroys all machines. If the script is killed
instead, they keep running and cost money until it is started again, which
destroys what is left over. Only instances with its own label are ever touched.
"""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import json
import math
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from remote_run import ROOT, ConnectionLost, Job, Machine, finished_parts, git

DEPTH = 16
PARTS = 196001
OLDER_PARTS = 119019  # of the plan that searches started with before
SLICES = "abcdefghijklmnop"
BRANCH = "main"

GPU = "RTX_5090"
# Many hosts have it cached. It includes nvcc, cmake and the other build tools.
IMAGE = "vastai/base-image:cuda-12.8.1-auto"
DISK = 20  # GB
LABEL = "gpu-perft-slice-"
BID_MARGIN = 13  # percent over the minimum bid
# A part takes about 20 s on average and some take half an hour. With fewer parts
# per GPU, too many GPUs would wait for the last ones.
PARTS_PER_GPU = 20

# Seconds.
POLL = 20
SEARCH_INTERVAL = 60
STATUS_INTERVAL = 60
WAITING_INTERVAL = 600
BOOT_TIMEOUT = 900
COPY_INTERVAL = 30
CREATE_RETRY = 600

# An instance must look stopped or missing this many times in a row.
LOST_POLLS = 3
# Rentals in a row that finished no part.
MAX_FAILURES = 3

stopping = False


def request_stop(*_: object) -> None:
    global stopping
    if not stopping:
        stopping = True
        say("stopping, wait until all instances are destroyed")


def say(text: str) -> None:
    try:
        print(f"{time.strftime('%H:%M:%S')} {text}", flush=True)
    except OSError:
        pass  # The terminal is gone, but the instances must still be destroyed.


def pause(seconds: float) -> None:
    end = time.monotonic() + seconds
    while not stopping and time.monotonic() < end:
        time.sleep(min(1, seconds))


class VastError(Exception):
    pass


def vast(*args: str, quiet: bool = False) -> object:
    """Calls the CLI. It exits with 0 even after errors, so check the output.

    Commands without a result are `quiet`.
    """
    try:
        result = subprocess.run(
            ["vastai", *args, "--raw"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=90,
            # Ctrl-C must not interrupt a rental halfway.
            start_new_session=True,
        )
    except subprocess.TimeoutExpired as error:
        raise VastError(f"vastai {args[0]} {args[1]} timed out") from error
    errors = result.stderr.strip()
    if result.returncode or (not quiet and not result.stdout.strip()):
        raise VastError(f"vastai {args[0]} {args[1]} failed: {errors or 'no output'}")
    if quiet:
        if '"error"' in errors:
            raise VastError(errors)
        return None
    try:
        return json.loads(result.stdout)
    except ValueError as error:
        raise VastError(f"unexpected output: {result.stdout.strip()[:200]}") from error


def list_instances() -> dict[int, dict]:
    """The instances that this script has created."""
    rows = vast("show", "instances")
    if not isinstance(rows, list):
        raise VastError(f"unexpected list of instances: {str(rows)[:200]}")
    return {
        row["id"]: row for row in rows if (row.get("label") or "").startswith(LABEL)
    }


@dataclass
class Offer:
    id: int
    machine: int
    gpus: int
    price: float  # whole machine per hour, with storage
    bid: float | None  # None for on-demand
    place: str

    def __str__(self) -> str:
        return (
            f"{self.gpus}x {GPU} at ${self.price / self.gpus:.3f} per GPU,"
            f" ${self.price:.2f}/h, machine {self.machine} in {self.place}"
        )


def find_offers(args: argparse.Namespace, small: bool) -> list[Offer]:
    """Offers within the price limit, the cheapest per GPU first.

    With `small` also those below --min-gpus.
    """
    # Separate searches, so that small offers do not use up the limit of results.
    sizes = [f"num_gpus>={args.min_gpus}"]
    if small:
        sizes.append(f"num_gpus<{args.min_gpus}")
    rows = []
    for size in sizes:
        found = vast(
            "search", "offers",
            f"gpu_name={GPU} {size} cuda_vers>=12.8 cpu_arch=amd64 reliability>0.95",
            "--storage", str(DISK), "--limit", "200",
            "--type", "on-demand" if args.on_demand else "bid", "-o", "dph",
        )  # fmt: skip
        if not isinstance(found, list):
            raise VastError(f"unexpected list of offers: {str(found)[:200]}")
        rows += found
    offers = []
    for row in rows:
        gpus = row["num_gpus"]
        limit = args.max_price * gpus
        if args.on_demand:
            bid, price = None, row["dph_total"]
        else:
            storage = (row.get("storage_cost") or 0) * DISK / (30 * 24)
            lowest = row.get("min_bid")
            if lowest is None:
                continue
            bid = min(lowest * (1 + args.bid_margin / 100), limit - storage)
            bid = math.floor(bid * 10000) / 10000
            if bid <= 0 or bid < lowest:
                continue
            price = bid + storage
        if price <= limit:
            place = row.get("geolocation") or "unknown place"
            offers.append(Offer(row["id"], row["machine_id"], gpus, price, bid, place))
    return sorted(offers, key=lambda offer: (offer.price / offer.gpus, -offer.gpus))


def choose(
    offers: list[Offer], left: int, tried: set[int], min_gpus: int
) -> Offer | None:
    """The cheapest offer per GPU that is not too large for the parts left.

    `offers` must be sorted by price per GPU. With fewer parts than `min_gpus`, a
    smaller machine is enough.
    """
    least, limit = min_gpus, max(min_gpus, left // PARTS_PER_GPU)
    if left < min_gpus:
        least, limit = 1, max(left, 1)
    free = [
        offer
        for offer in offers
        if offer.machine not in tried and offer.gpus >= least
    ]
    for offer in free:
        if offer.gpus <= limit:
            return offer
    # The additional GPUs would mostly be idle, so the total price counts.
    return min(free, key=lambda offer: offer.price, default=None)


def divide(parts: int, name: str) -> range:
    size = -(-parts // len(SLICES))
    first = SLICES.index(name) * size
    return range(first, min(first + size, parts))


def slice_range(directory: Path, name: str) -> range:
    """The parts of a slice. All slices follow the plan of those already started."""
    for other in SLICES:
        path = directory / f"{other}.json"
        if path.exists():
            older = divide(OLDER_PARTS, other)
            if json.loads(path.read_text())["parts"] == f"{older[0]}-{older[-1]}":
                return divide(OLDER_PARTS, name)
            break
    return divide(PARTS, name)


def count_finished(directory: Path, name: str) -> int:
    path = directory / f"{name}.txt"
    if not path.exists():
        return 0
    done = finished_parts(path.read_bytes())
    return sum(part in done for part in slice_range(directory, name))


def count_left(directory: Path, name: str) -> int:
    return len(slice_range(directory, name)) - count_finished(directory, name)


def is_watched(directory: Path, name: str) -> bool:
    """Whether some remote_run.py works on the slice."""
    path = directory / f"{name}.lock"
    if not path.exists():
        return False
    with open(path) as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def open_slices(args: argparse.Namespace, busy: set[str]) -> list[str]:
    """Slices to work on, those with finished parts first."""
    counts = {
        name: count_finished(args.dir, name)
        for name in args.slices
        if name not in busy and not is_watched(args.dir, name)
    }
    names = [name for name in counts if counts[name] < len(slice_range(args.dir, name))]
    return sorted(names, key=lambda name: (counts[name] == 0, name))


def addresses(row: dict) -> list[tuple[str, int]]:
    """The direct address and that of the proxy, as far as they are known."""
    found = []
    ports = (row.get("ports") or {}).get("22/tcp")
    if ports and row.get("public_ipaddr"):
        found.append((row["public_ipaddr"].strip(), int(ports[0]["HostPort"])))
    if row.get("ssh_host") and row.get("ssh_port"):
        found.append((row["ssh_host"], int(row["ssh_port"])))
    return found


def ssh_command(address: tuple[str, int]) -> str:
    return f"ssh -p {address[1]} {shlex.quote('root@' + address[0])}"


def answers(address: tuple[str, int], known_hosts: Path) -> bool:
    try:
        Machine(ssh_command(address), known_hosts).run("true", timeout=30)
        return True
    except (ConnectionLost, SystemExit):
        return False


def save(args: argparse.Namespace, name: str, targets: list[tuple[str, int]]) -> None:
    """Copies the checkpoint once more. Failing only loses the latest parts."""
    if name not in SLICES or not (args.dir / f"{name}.json").exists():
        return
    job = None
    try:
        job = Job(
            argparse.Namespace(
                job=name, dir=args.dir, depth=None, parts=None, branch=BRANCH
            )
        )
        for address in targets:
            try:
                job.pull(Machine(ssh_command(address), args.known_hosts))
                return
            except ConnectionLost:
                continue
        say(f"{name}: no connection for a last copy of the checkpoint")
    except (SystemExit, OSError, ValueError) as error:
        say(f"{name}: no last copy of the checkpoint: {error}")
    finally:
        if job:
            job.lock.close()


def destroy(instance: int) -> None:
    """The caller must check the list of instances and repeat this if needed."""
    try:
        vast("destroy", "instance", str(instance), "--yes", quiet=True)
        say(f"destroying instance {instance}")
    except VastError as error:
        say(f"instance {instance} was not destroyed: {error}")


def read_speed(log: str) -> float | None:
    """The latest speed in tnps from the output of remote_run.py.

    That of the last 5 minutes if there is one, else the average of this run.
    """
    latest = log[log.rfind(" saved ") :]
    # Without a connection the last known speed is outdated.
    if "no connection" in latest:
        return None
    number = r"(\d[\d.e]*)"
    found = re.findall(rf"\| {number} tnps(?: \(5 min: {number}\))?", latest)
    return float(found[-1][1] or found[-1][0]) if found else None


def die_with_parent() -> None:
    ctypes.CDLL(None).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG


@dataclass
class Rental:
    name: str  # of the slice
    instance: int
    offer: Offer
    parts: int  # finished before
    rented: float = field(default_factory=time.monotonic)
    row: dict = field(default_factory=dict)
    lost_polls: int = 0
    renewed: set = field(default_factory=set)  # addresses without old host keys
    address: tuple[str, int] | None = None
    watcher: subprocess.Popen | None = None
    log: Path | None = None
    log_start: int = 0  # earlier output is from other machines

    def speed(self) -> float | None:
        if not self.log:
            return None
        with open(self.log, "rb") as file:
            size = file.seek(0, os.SEEK_END)
            file.seek(max(self.log_start, size - 8192))
            return read_speed(file.read().decode(errors="replace"))

    def start(self, args: argparse.Namespace, address: tuple[str, int]) -> None:
        self.address = address
        parts = slice_range(args.dir, self.name)
        self.log = args.dir / f"{self.name}.log"
        with open(self.log, "a") as log:
            self.log_start = log.seek(0, os.SEEK_END)
            self.watcher = subprocess.Popen(
                [
                    sys.executable, str(ROOT / "scripts" / "remote_run.py"),
                    self.name, ssh_command(address),
                    "--depth", str(DEPTH), "--parts", f"{parts[0]}-{parts[-1]}",
                    "--branch", BRANCH, "--dir", str(args.dir),
                    "--interval", str(COPY_INTERVAL),
                ],  # fmt: skip
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
                start_new_session=True,
                preexec_fn=die_with_parent,
            )

    def stop_watcher(self) -> None:
        if self.watcher and self.watcher.poll() is None:
            self.watcher.terminate()
            try:
                self.watcher.wait(10)
            except subprocess.TimeoutExpired:
                self.watcher.kill()
                self.watcher.wait()


class Runner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.rentals: dict[int, Rental] = {}
        self.known: set[int] = set()  # every instance rented by this run
        self.avoided: dict[int, float] = {}  # machines, until when
        self.strays = 0  # instances that still have to go
        self.failures = 0
        self.next_search = 0.0
        self.next_status = 0.0
        self.next_waiting = 0.0

    def run(self) -> int:
        """Returns once all slices are finished or a stop is requested."""
        while not stopping:
            try:
                rows = list_instances()
            except VastError as error:
                say(str(error))
                pause(POLL)
                continue
            self.remove_strays(rows)
            for rental in list(self.rentals.values()):
                if not stopping:
                    self.check(rental, rows.get(rental.instance))
            if self.failures >= MAX_FAILURES:
                say(f"{self.failures} rentals in a row finished no part, giving up")
                say(f"see the logs of the slices in {self.args.dir}")
                return 1
            busy = {rental.name for rental in self.rentals.values()}
            waiting = open_slices(self.args, busy)
            if not waiting and not self.rentals and not self.strays:
                say("no slices are left")
                return 0
            if waiting and not stopping:
                self.rent(waiting)
            self.print_status()
            pause(POLL)
        return 130

    def remove_strays(self, rows: dict[int, dict]) -> None:
        strays = [row for row in rows.values() if row["id"] not in self.rentals]
        self.strays = len(strays)
        for row in strays:
            if row["id"] not in self.known:
                say(f"found instance {row['id']}, which this run does not use")
                self.known.add(row["id"])
                save(self.args, row["label"][len(LABEL) :], addresses(row))
            destroy(row["id"])

    def check(self, rental: Rental, row: dict | None) -> None:
        if rental.watcher and rental.watcher.poll() is not None:
            total = len(slice_range(self.args.dir, rental.name))
            finished = count_finished(self.args.dir, rental.name) == total
            if rental.watcher.returncode == 0 and finished:
                self.end(rental, "finished", copy=False)
            else:
                log = self.args.dir / f"{rental.name}.log"
                self.end(rental, f"the search was lost, see {log}", avoid=True)
            return

        if row is None:
            rental.lost_polls += 1
            if rental.lost_polls >= LOST_POLLS:
                self.end(rental, "the instance has disappeared", copy=False)
            return
        rental.row = row
        states = {row.get("actual_status"), row.get("intended_status")}
        if states & {"stopped", "exited"}:
            rental.lost_polls += 1
            if rental.lost_polls >= LOST_POLLS:
                # Others may outbid us at any time, which is not a failure.
                outbid = rental.offer.bid is not None
                reason = "outbid" if outbid else "the instance was stopped"
                self.end(rental, reason, copy=False, failure=not outbid)
            return
        rental.lost_polls = 0

        price = row.get("dph_total")
        limit = self.args.max_price * rental.offer.gpus
        if price is not None and price > limit * 1.02:
            reason = f"it costs ${price:.3f}/h, more than ${limit:.3f}/h"
            self.end(rental, reason, avoid=True)
            return

        if rental.watcher:
            return
        if row.get("actual_status") == "running":
            for address in addresses(row):
                if address not in rental.renewed:
                    # Ports are reused, and every container has its own host key.
                    rental.renewed.add(address)
                    host = f"[{address[0]}]:{address[1]}"
                    subprocess.run(
                        ["ssh-keygen", "-R", host, "-f", str(self.args.known_hosts)],
                        capture_output=True,
                    )
                if answers(address, self.args.known_hosts):
                    if not stopping:
                        say(f"{rental.name}: connected, {ssh_command(address)}")
                        rental.start(self.args, address)
                    return
        if time.monotonic() - rental.rented > BOOT_TIMEOUT:
            message = str(row.get("status_msg") or "no message").strip()
            self.end(rental, f"it did not start: {message}", avoid=True)

    def end(
        self,
        rental: Rental,
        reason: str,
        copy: bool = True,
        avoid: bool = False,
        failure: bool = True,
    ) -> None:
        rental.stop_watcher()
        if copy and rental.address:
            save(self.args, rental.name, [rental.address])
        # If this fails, the instance is a stray and will be destroyed later.
        del self.rentals[rental.instance]
        destroy(rental.instance)
        parts = count_finished(self.args.dir, rental.name)
        total = len(slice_range(self.args.dir, rental.name))
        say(f"{rental.name}: {reason}, {parts}/{total} parts")
        if avoid:
            self.avoided[rental.offer.machine] = math.inf
        if parts > rental.parts:
            self.failures = 0
        elif failure:
            self.failures += 1
        self.next_search = 0

    def rent(self, waiting: list[str]) -> None:
        free = self.args.max_instances - len(self.rentals) - self.strays
        if free <= 0 or time.monotonic() < self.next_search:
            return
        self.next_search = time.monotonic() + SEARCH_INTERVAL
        names = waiting[:free]
        left = {name: count_left(self.args.dir, name) for name in names}
        try:
            offers = find_offers(self.args, min(left.values()) < self.args.min_gpus)
        except VastError as error:
            say(str(error))
            return
        now = time.monotonic()
        tried = {machine for machine, end in self.avoided.items() if now < end}
        while names:
            if stopping:
                return
            name = names[0]
            offer = choose(offers, left[name], tried, self.args.min_gpus)
            if offer is None:
                break
            # A machine has overlapping offers for different numbers of GPUs.
            tried.add(offer.machine)
            say(f"{name}: renting {offer}")
            command = [
                "create", "instance", str(offer.id), "--image", self.args.image,
                "--disk", str(DISK), "--label", LABEL + name,
                "--ssh", "--direct", "--cancel-unavail",
            ]  # fmt: skip
            if offer.bid is not None:
                command += ["--bid_price", f"{offer.bid:.4f}"]
            try:
                reply = vast(*command)
                if not isinstance(reply, dict) or not reply.get("new_contract"):
                    raise VastError(f"unexpected reply: {str(reply)[:200]}")
            except VastError as error:
                # It may exist anyway. Then the next list shows it as a stray, so
                # rent nothing else before that.
                say(f"{name}: not rented: {error}")
                # Usually somebody else was faster. Try the other machines first.
                self.avoided[offer.machine] = now + CREATE_RETRY
                self.next_search = 0
                return
            instance = int(reply["new_contract"])
            self.known.add(instance)
            parts = count_finished(self.args.dir, name)
            self.rentals[instance] = Rental(name, instance, offer, parts)
            names.pop(0)
        if names and now >= self.next_waiting:
            self.next_waiting = now + WAITING_INTERVAL
            say(
                f"no more offers up to ${self.args.max_price} per GPU and hour,"
                f" {len(names)} more wanted, still looking"
            )

    def print_status(self) -> None:
        if not self.rentals or time.monotonic() < self.next_status:
            return
        self.next_status = time.monotonic() + STATUS_INTERVAL
        total = total_speed = 0.0
        for rental in self.rentals.values():
            price = rental.row.get("dph_total") or rental.offer.price
            total += price
            state = rental.row.get("actual_status") or "created"
            speed = rental.speed()
            if speed is not None:
                total_speed += speed
                state = f"{speed:,.0f} tnps"
            elif rental.watcher:
                state = "searching"
            say(
                f"{rental.name}: {count_finished(self.args.dir, rental.name)}"
                f"/{len(slice_range(self.args.dir, rental.name))} parts,"
                f" {rental.offer.gpus}x {GPU},"
                f" ${price:.2f}/h, {state}"
            )
        speeds = f", {total_speed:,.0f} tnps" if total_speed else ""
        say(f"{len(self.rentals)} instances, ${total:.2f}/h{speeds}")

    def close(self) -> bool:
        """Saves and destroys everything. False if an instance may be left."""
        for rental in self.rentals.values():
            rental.stop_watcher()
        for rental in self.rentals.values():
            if rental.address:
                save(self.args, rental.name, [rental.address])
        left = set(self.rentals)
        for instance in left:
            destroy(instance)
        # A new instance may take a moment to appear in the list.
        empty = 0
        for _ in range(20):
            time.sleep(min(3, POLL))
            try:
                left = set(list_instances())
            except VastError as error:
                say(str(error))
                continue
            empty = 0 if left else empty + 1
            if empty == 2:
                return True
            for instance in left:
                destroy(instance)
        ids = " ".join(map(str, sorted(left))) or "unknown"
        say(f"INSTANCES MAY STILL BE RUNNING AND COST MONEY: {ids}")
        say("check https://cloud.vast.ai/instances/ and destroy them there")
        return False


def dry_run(args: argparse.Namespace) -> int:
    for instance, row in list_instances().items():
        print(f"would destroy leftover instance {instance}, {row['label']}")
    names = open_slices(args, set())
    print(f"open slices: {' '.join(names) or 'none'}")
    names = names[: args.max_instances]
    left = {name: count_left(args.dir, name) for name in names}
    offers = find_offers(args, min(left.values(), default=0) < args.min_gpus)
    chosen: dict[int, str] = {}
    machines: set[int] = set()
    for name in names:
        offer = choose(offers, left[name], machines, args.min_gpus)
        if offer is None:
            break
        machines.add(offer.machine)
        chosen[offer.id] = f"  <- slice {name}, {left[name]} parts left"
    print(f"{len(offers)} offers up to ${args.max_price} per GPU and hour")
    for offer in offers:
        print(f"  {offer}{chosen.get(offer.id, '')}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--max-price", type=float, required=True, help="dollars per GPU and hour"
    )
    parser.add_argument(
        "--max-instances", type=int, default=1, help="at the same time, 1 by default"
    )
    parser.add_argument(
        "--min-gpus",
        type=int,
        default=1,
        help="per instance, 1 by default. Slices with fewer parts left may get fewer",
    )
    parser.add_argument(
        "--bid-margin",
        type=float,
        default=BID_MARGIN,
        metavar="PERCENT",
        help=f"bid this much over the minimum, but never over --max-price,"
        f" {BID_MARGIN} by default",
    )
    parser.add_argument(
        "--slices", default=",".join(SLICES), help="such as d,e, all by default"
    )
    parser.add_argument(
        "--on-demand", action="store_true", help="rent machines that nobody can outbid"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="show the offers and rent nothing"
    )
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--dir", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    if not (args.max_price > 0 and math.isfinite(args.max_price)):
        parser.error("--max-price must be positive")
    if args.max_instances < 1 or args.min_gpus < 1:
        parser.error("--max-instances and --min-gpus must be at least 1")
    if not (args.bid_margin >= 0 and math.isfinite(args.bid_margin)):
        parser.error("--bid-margin must not be negative")
    args.slices = args.slices.split(",")
    if any(len(name) != 1 or name not in SLICES for name in args.slices):
        parser.error("--slices expects letters from a to p, such as d,e")
    args.dir = args.dir.resolve()
    args.known_hosts = args.dir / "known_hosts"
    return args


def main() -> int:
    args = parse_args()
    if not shutil.which("vastai"):
        sys.exit("vastai is missing, see https://docs.vast.ai/cli/get-started")
    try:
        if args.dry_run:
            return dry_run(args)
        # Find local problems before anything costs money.
        git("rev-parse", "--verify", f"refs/heads/{BRANCH}")
        open_slices(args, set())
        list_instances()
    except VastError as error:
        sys.exit(f"{error}\nIs the key set? Use: vastai set api-key KEY")
    except ValueError as error:
        sys.exit(f"cannot read the checkpoints: {error}")

    args.dir.mkdir(parents=True, exist_ok=True)
    # Two runners would destroy each other's instances.
    lock = open(args.dir / "vast.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("vast_run.py is already running")

    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, request_stop)
    runner = Runner(args)
    code = 1
    try:
        code = runner.run()
    finally:
        if not runner.close():
            code = 1
    return code


if __name__ == "__main__":
    sys.exit(main())
