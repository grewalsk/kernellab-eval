"""Run a Metal allocator or HTTP client replay under an external macOS physical footprint monitor.

Sample one child, including load and audit. This is an observed high-water
mark. Allocations between samples can exceed it. The optional stop threshold
cannot prevent system memory pressure.
"""

import argparse
import ctypes
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time


def reader():
    """Use Darwin's rusage_info_v0 layout from sys/resource.h."""
    if sys.platform != "darwin":
        raise OSError("Physical footprint sampling requires macOS")
    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    # 16-byte UUID followed by ten uint64 fields. ri_phys_footprint is
    # the eighth uint64 after the UUID, at byte offset 72.
    info = (ctypes.c_uint64 * 12)()
    usage = lib.proc_pid_rusage
    usage.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
    usage.restype = ctypes.c_int

    def read(pid):
        if usage(pid, 0, ctypes.byref(info)):
            return None
        return info[9]

    return read


def watch(child, read, threshold):
    start = time.monotonic()
    samples = []
    peak = 0
    reason = "exit"
    try:
        while child.poll() is None:
            size = read(child.pid)
            if size is None:
                if child.poll() is None:
                    raise OSError("Lost access to the replay process")
                break
            peak = max(peak, size)
            elapsed = time.monotonic() - start
            if not samples or elapsed >= samples[-1][0] + 0.25:
                samples.append([round(elapsed, 3), size])
            if threshold and size > threshold:
                reason = "memory"
                break
            time.sleep(0.018)
    finally:
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
    return dict(
        stop=reason,
        code=child.returncode,
        peak_observed=peak,
        threshold=threshold,
        samples=samples,
        elapsed_s=time.monotonic() - start,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--state", type=Path, default=Path(".kernellab"))
    cli.add_argument("--workload", type=Path, required=True)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--passes", type=int, help="Allocator replay passes (default 2)")
    mode.add_argument(
        "--client-check",
        type=Path,
        metavar="INDEPENDENT",
        help="Run the one- and eight-client replay using this independent record",
    )
    mode.add_argument(
        "--compare-clients",
        nargs=3,
        metavar=("PREVIOUS", "SELECTED_CHECK", "PRIOR_CHECK"),
        help="Compare a client deployment with the earlier array plan on the extra Yelp split",
    )
    mode.add_argument(
        "--varying-clients",
        nargs=2,
        metavar=("SINGLE_CHECK", "BURST_CHECK"),
        help="Alternate one and eight callers with two verified client releases",
    )
    cli.add_argument("--min-quality", type=float, help="Replay floor for --client-check")
    cli.add_argument("--limit-mib", type=int, help="Stop the replay above this observed size")
    cli.add_argument("--output", type=Path, required=True, help="Replay JSON")
    cli.add_argument("--samples", type=Path, required=True, help="Process samples JSON")
    args = cli.parse_args()
    if args.limit_mib is not None and args.limit_mib < 1:
        cli.error("Choose a positive footprint threshold")
    if args.samples.resolve() == args.output.resolve() or any(
        p.exists() or not p.parent.is_dir() for p in (args.output, args.samples)
    ):
        cli.error("Choose two fresh output files in existing directories")
    if args.varying_clients is not None:
        if args.min_quality is not None:
            cli.error("The varying load test uses the saved 75% quality floor")
        single, burst = args.varying_clients
        replay = ["scripts.varying_replay", "--single", single, "--burst", burst]
    elif args.compare_clients is not None:
        if args.min_quality is not None:
            cli.error("The additional client test uses the saved 75% quality floor")
        previous, selected, prior = args.compare_clients
        replay = [
            "scripts.traffic_replay",
            "--previous",
            previous,
            "--selected",
            selected,
            "--prior",
            prior,
        ]
    elif args.client_check is None:
        if args.min_quality is not None:
            cli.error("--min-quality requires --client-check")
        replay = [
            "scripts.allocator_replay",
            "--passes",
            str(2 if args.passes is None else args.passes),
        ]
    else:
        replay = ["scripts.client_replay", "--independent", str(args.client_check)]
        if args.min_quality is not None:
            replay.extend(["--min-quality", str(args.min_quality)])
    cmd = [
        sys.executable,
        "-m",
        *replay,
        "--state",
        str(args.state),
        "--workload",
        str(args.workload),
        "--output",
        str(args.output),
    ]
    try:
        read = reader()
        with subprocess.Popen(cmd) as child:
            stats = watch(child, read, (args.limit_mib or 0) * 2**20)
        passed = stats["stop"] == "exit" and stats["code"] == 0
        if passed:
            stats["record"] = sha256(args.output.read_bytes()).hexdigest()
        with args.samples.open("x", encoding="utf-8") as f:
            json.dump(stats, f, indent=2, allow_nan=False)
            f.write("\n")
        print(f"Sampled process peak {stats['peak_observed'] / 2**20:.1f} MiB")
        if not passed:
            cli.error("Replay stopped. See the recorded exit code and footprint.")
    except OSError as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
