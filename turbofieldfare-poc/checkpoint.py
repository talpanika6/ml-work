"""On-disk checkpoint format + zero-copy mmap reader.

Format (single file, ".tfw"):

    [0  ..  8)            uint64 little-endian: length of the header JSON
    [8  ..  8+hlen)       header JSON (utf-8)
    padding to ALIGN
    tensor blobs, each starting on an ALIGN boundary

The header records, for every tensor, its dtype, shape, byte offset and byte
length. Offsets are 16 KB aligned so that:

  * madvise(MADV_DONTNEED) can drop exactly one tensor's pages without
    touching its neighbours, and
  * on Apple Silicon (16 KB pages) the mapped range can be handed straight to
    MTLDevice.makeBuffer(bytesNoCopy:) with no copy at all.

Nothing here is clever. It is deliberately close to what safetensors does,
minus the parts that would get in the way of page-level control.
"""

import json
import mmap
import os
import struct

import numpy as np

from config import ALIGN, MoEConfig

MAGIC_HEADER_LEN_BYTES = 8


def _align_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) // a * a


class CheckpointWriter:
    """Streams tensors to disk one at a time so we never hold the model in RAM.

    Used in two passes: first `plan()` every tensor to compute offsets, then
    write the header, then `write()` the data in the same order.
    """

    def __init__(self, path: str, config: MoEConfig):
        self.path = path
        self.config = config
        self.index: dict[str, dict] = {}
        self._cursor = 0
        self._order: list[str] = []

    def plan(self, name: str, shape: tuple[int, ...], dtype=np.float32) -> None:
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        self.index[name] = {
            "dtype": np.dtype(dtype).name,
            "shape": list(shape),
            "offset": 0,          # filled in by finalize_plan()
            "nbytes": nbytes,
        }
        self._order.append(name)

    def finalize_plan(self) -> int:
        """Lay out the header and every tensor. Returns total file size."""
        header = {"config": self.config.to_dict(), "align": ALIGN, "tensors": self.index}
        # The header contains the offsets, and the offsets depend on the header
        # length, so we pad the header to a fixed ALIGN-sized region and only
        # then assign offsets. One re-serialisation is enough because padding
        # absorbs the size change from writing real offsets.
        blob_start = _align_up(MAGIC_HEADER_LEN_BYTES + len(json.dumps(header).encode()) + ALIGN)
        cursor = blob_start
        for name in self._order:
            self.index[name]["offset"] = cursor
            cursor = _align_up(cursor + self.index[name]["nbytes"])
        self._blob_start = blob_start
        self._total = cursor
        return cursor

    def write_all(self, producer) -> None:
        """`producer(name, spec) -> np.ndarray` is called once per tensor."""
        header = {"config": self.config.to_dict(), "align": ALIGN, "tensors": self.index}
        blob = json.dumps(header).encode()
        assert MAGIC_HEADER_LEN_BYTES + len(blob) <= self._blob_start, "header outgrew its slot"

        with open(self.path, "wb") as f:
            f.write(struct.pack("<Q", len(blob)))
            f.write(blob)
            f.write(b"\0" * (self._blob_start - MAGIC_HEADER_LEN_BYTES - len(blob)))
            for name in self._order:
                spec = self.index[name]
                assert f.tell() == spec["offset"], f"layout drift at {name}"
                arr = producer(name, spec)
                assert arr.dtype == np.dtype(spec["dtype"]), name
                assert arr.nbytes == spec["nbytes"], name
                f.write(np.ascontiguousarray(arr).tobytes())
                pad = _align_up(spec["offset"] + spec["nbytes"]) - (spec["offset"] + spec["nbytes"])
                f.write(b"\0" * pad)
        assert os.path.getsize(self.path) == self._total


class MmapCheckpoint:
    """Read-only, shared, zero-copy view over the checkpoint.

    Every tensor handed out is a numpy view onto the mapping. No tensor is ever
    copied into anonymous memory, so a page is resident only while something is
    reading it (or until the cache decides to drop it).
    """

    def __init__(self, path: str):
        self.path = path
        self._fd = os.open(path, os.O_RDONLY)
        self.size = os.fstat(self._fd).st_size
        self._mm = mmap.mmap(self._fd, 0, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
        hlen = struct.unpack("<Q", self._mm[:MAGIC_HEADER_LEN_BYTES])[0]
        header = json.loads(self._mm[MAGIC_HEADER_LEN_BYTES:MAGIC_HEADER_LEN_BYTES + hlen])
        self.config = MoEConfig.from_dict(header["config"])
        self.index = header["tensors"]
        self.align = header.get("align", ALIGN)
        self._view = memoryview(self._mm)
        # Base address of the mapping, so /proc/self/smaps can be asked how much
        # of *this* VMA is resident (as opposed to process-wide RSS).
        self.base_address = np.frombuffer(
            self._view, dtype=np.uint8, count=1, offset=0).__array_interface__["data"][0]

    # -- tensor access -----------------------------------------------------
    def tensor(self, name: str) -> np.ndarray:
        spec = self.index[name]
        arr = np.frombuffer(
            self._view, dtype=np.dtype(spec["dtype"]),
            count=int(np.prod(spec["shape"])), offset=spec["offset"],
        )
        return arr.reshape(spec["shape"])

    def span(self, name: str) -> tuple[int, int]:
        spec = self.index[name]
        return spec["offset"], spec["nbytes"]

    # -- page control ------------------------------------------------------
    def evict(self, offset: int, nbytes: int) -> None:
        """Drop these pages from our resident set.

        The data stays clean in the OS page cache, so a later re-read is a
        cheap minor fault if the cache still has it and a disk read if not.
        This is the operation that makes the RAM ceiling real.
        """
        page = mmap.PAGESIZE
        start = offset // page * page
        end = min(_align_up(offset + nbytes, page), self.size)
        if end > start:
            self._mm.madvise(mmap.MADV_DONTNEED, start, end - start)

    def prefetch(self, offset: int, nbytes: int) -> None:
        """Ask the kernel to start pulling these pages in, asynchronously."""
        page = mmap.PAGESIZE
        start = offset // page * page
        end = min(_align_up(offset + nbytes, page), self.size)
        if end > start:
            self._mm.madvise(mmap.MADV_WILLNEED, start, end - start)

    def drop_page_cache(self) -> None:
        """Best-effort cold start: evict this file from the OS page cache.

        Unprivileged and file-scoped, unlike /proc/sys/vm/drop_caches.
        """
        try:
            os.posix_fadvise(self._fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except (AttributeError, OSError):
            pass

    def close(self) -> None:
        # Any numpy view still alive holds an export on the buffer; the OS
        # reclaims the mapping at exit either way, so this is best-effort.
        try:
            self._view.release()
            self._mm.close()
        except BufferError:
            pass
        os.close(self._fd)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
