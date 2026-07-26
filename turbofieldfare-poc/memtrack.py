"""Process memory / fault / block-IO instrumentation.

Everything here reads /proc, so the numbers are what the kernel thinks, not
what the program claims. The three that matter:

  VmRSS / VmHWM  resident set, current and peak -- the "how much RAM" number
  majflt         major faults: pages that had to come off the disk
  read_bytes     bytes this process actually pulled from the block device
"""

import os
import resource
import threading
import time


def _proc_status() -> dict[str, int]:
    out = {}
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(("VmRSS:", "VmHWM:", "VmSize:", "RssFile:", "RssAnon:")):
                key, val = line.split(":", 1)
                out[key] = int(val.strip().split()[0]) * 1024
    return out


def rss() -> int:
    return _proc_status().get("VmRSS", 0)


def peak_rss() -> int:
    hwm = _proc_status().get("VmHWM")
    if hwm:
        return hwm
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def rss_breakdown() -> dict[str, int]:
    s = _proc_status()
    return {"rss": s.get("VmRSS", 0),
            "file_backed": s.get("RssFile", 0),   # the mmap'd weights
            "anonymous": s.get("RssAnon", 0)}     # activations, KV cache, numpy scratch


def faults() -> dict[str, int]:
    with open("/proc/self/stat") as f:
        fields = f.read().rsplit(") ", 1)[1].split()
    # after the comm field: state(0) ppid(1) pgrp(2) sid(3) tty(4) tpgid(5)
    # flags(6) minflt(7) cminflt(8) majflt(9) cmajflt(10)
    return {"minor": int(fields[7]), "major": int(fields[9])}


def block_io() -> dict[str, int]:
    """Bytes fetched from / sent to the block layer. Zero if /proc/self/io is
    unavailable (some container configs hide it)."""
    out = {"read_bytes": 0, "write_bytes": 0}
    try:
        with open("/proc/self/io") as f:
            for line in f:
                k, v = line.split(":", 1)
                if k in out:
                    out[k] = int(v)
    except OSError:
        pass
    return out


def mapping_rss(addr: int) -> int:
    """Resident bytes of the single VMA containing `addr`.

    Process RSS also counts the interpreter, numpy's shared objects and our own
    activations. This isolates one number: how much of the *checkpoint mapping*
    is actually in RAM right now. That is the claim the POC is making.
    """
    try:
        with open("/proc/self/smaps") as f:
            in_region = False
            for line in f:
                if "-" in line.split()[0] and line[0].isalnum() and ":" not in line.split()[0]:
                    lo, _, hi = line.split()[0].partition("-")
                    try:
                        in_region = int(lo, 16) <= addr < int(hi, 16)
                    except ValueError:
                        in_region = False
                elif in_region and line.startswith("Rss:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return 0


class Snapshot(dict):
    """A point-in-time reading of every counter above."""

    @staticmethod
    def take() -> "Snapshot":
        s = Snapshot(rss_breakdown())
        s["peak_rss"] = peak_rss()
        s.update({f"flt_{k}": v for k, v in faults().items()})
        s.update(block_io())
        s["t"] = time.time()
        return s

    def delta(self, other: "Snapshot") -> "Snapshot":
        return Snapshot({k: self[k] - other.get(k, 0) for k in self})


class RssSampler(threading.Thread):
    """Polls RSS in the background so we see the real peak, not just the value
    at the moments we happened to look."""

    def __init__(self, interval: float = 0.02, mapping_addr: int = 0):
        super().__init__(daemon=True)
        self.interval = interval
        self.mapping_addr = mapping_addr
        self.samples: list[tuple[float, int]] = []
        self.mapping_samples: list[int] = []
        self._stop_evt = threading.Event()

    def run(self) -> None:
        t0 = time.time()
        while not self._stop_evt.is_set():
            self.samples.append((time.time() - t0, rss()))
            if self.mapping_addr:
                self.mapping_samples.append(mapping_rss(self.mapping_addr))
            self._stop_evt.wait(self.interval)

    def stop(self) -> None:
        self._stop_evt.set()
        self.join(timeout=1.0)

    @property
    def peak(self) -> int:
        return max((v for _, v in self.samples), default=0)

    @property
    def mean(self) -> int:
        return int(sum(v for _, v in self.samples) / len(self.samples)) if self.samples else 0

    @property
    def mapping_peak(self) -> int:
        return max(self.mapping_samples, default=0)

    @property
    def mapping_mean(self) -> int:
        n = len(self.mapping_samples)
        return int(sum(self.mapping_samples) / n) if n else 0


def reset_peak_rss() -> None:
    """Reset VmHWM so a later peak reading covers only the phase we care about.

    Needs a writable /proc/self/clear_refs (kernel >= 4.0); silently does
    nothing otherwise, in which case use RssSampler.peak instead.
    """
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
    except OSError:
        pass


def page_cache_hint() -> str:
    """How much RAM the host has, for context when reading the numbers."""
    try:
        with open("/proc/meminfo") as f:
            info = {k.strip(): int(v.split()[0]) * 1024
                    for k, v in (line.split(":", 1) for line in f)}
        return (f"host RAM {info['MemTotal'] / 2**30:.1f} GB, "
                f"page cache {info.get('Cached', 0) / 2**30:.1f} GB")
    except OSError:
        return "unknown"
