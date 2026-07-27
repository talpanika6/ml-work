# Porting this to Swift + Metal

The Python POC in this folder proves the mechanism. This document maps each
piece of it to what a real Apple Silicon runtime -- TurboFieldfare's stack --
has to do instead, and flags the places where macOS does *not* behave like
Linux. Nothing here has been compiled or benchmarked; it is a design map, and
the macOS-specific claims should be verified on a Mac before you rely on them.

## The one-paragraph version

Unified memory is what makes this worth doing on a Mac. On a discrete-GPU
machine, a weight that is mmap'd into host RAM still has to be copied across
PCIe before the GPU can multiply by it, so "stream from disk" turns into "stream
from disk, then copy again". On Apple Silicon the CPU and GPU address the same
physical pages, so an mmap'd, page-aligned range of a weights file can be handed
to Metal as a buffer with **no copy at all**. Disk -> page cache -> GPU, one hop.

## Piece by piece

| POC (Python / Linux) | Swift / Metal / macOS |
|---|---|
| `mmap.mmap(fd, 0, MAP_SHARED, PROT_READ)` | `mmap(nil, len, PROT_READ, MAP_SHARED, fd, 0)` via Darwin, or `Data(contentsOf:options:.alwaysMapped)`. Prefer raw `mmap` -- you need the exact base pointer. |
| `np.frombuffer(view, offset:, count:)` | `UnsafeRawPointer(base + offset).bindMemory(to:capacity:)`, or go straight to a `MTLBuffer` (below). |
| numpy BLAS matmul on the mapped view | `MTLBuffer` + a compute kernel, or `MPSMatrixMultiplication`. |
| `madvise(MADV_DONTNEED)` to evict | **`madvise(MADV_FREE_REUSABLE)`** -- see "Eviction" below. `MADV_DONTNEED` exists on Darwin but is not the right call. |
| `madvise(MADV_WILLNEED)` to prefetch | Same call exists. For large sequential pulls, a background `DispatchQueue` doing `read(2)` into `/dev/null`-style touch loops is more predictable. |
| `posix_fadvise(POSIX_FADV_DONTNEED)` for a cold start | **Does not exist on macOS.** Use `fcntl(fd, F_NOCACHE, 1)` to bypass the unified buffer cache for that descriptor. |
| `/proc/self/smaps` for per-mapping RSS | `mach_vm_region` / `proc_pidinfo(PROC_PIDREGIONINFO)`, or `task_info(TASK_VM_INFO)` for `phys_footprint`. **`phys_footprint` is the number that matters** -- it is what jetsam kills you on. |
| `/proc/self/stat` minor/major faults | `task_info(TASK_EVENTS_INFO)` -> `faults`, `pageins`. |

## Alignment: the detail that decides whether this works

Apple Silicon uses **16 KB pages**, not 4 KB. Two things depend on it:

1. `madvise` ranges must be 16 KB aligned or the kernel rounds inward and you
   silently fail to free the edges of each expert.
2. `MTLDevice.makeBuffer(bytesNoCopy:length:options:deallocator:)` **requires**
   a page-aligned pointer and a page-aligned length. Miss it and Metal falls
   back to copying, which defeats the entire design.

The POC's checkpoint format already aligns every tensor to 16 KB
(`ALIGN = 16384` in `config.py`), so a `.tfw` file written on Linux is directly
mappable on a Mac. That was deliberate: keep the format Mac-ready even though
the POC runs on 4 KB pages.

```swift
// Zero-copy: the GPU reads the page cache directly.
let expert = device.makeBuffer(
    bytesNoCopy: base.advanced(by: spec.offset),
    length: spec.alignedLength,          // must be a multiple of 16384
    options: .storageModeShared,         // unified memory; no blit needed
    deallocator: nil                     // the mmap owns this memory, not Metal
)!
```

## Eviction on macOS

This is the part that does not port line-for-line.

`MADV_DONTNEED` on Darwin is accepted but does not reliably return pages for a
file mapping the way Linux does. The Darwin-specific pair is:

* `madvise(ptr, len, MADV_FREE_REUSABLE)` -- tell the kernel these pages can be
  reclaimed and, importantly, **drop them out of your `phys_footprint`**.
* `madvise(ptr, len, MADV_FREE_REUSE)` -- tell it you are about to touch them
  again, so the accounting goes back to being yours.

Verify with `task_info(TASK_VM_INFO)` -> `phys_footprint` after evicting, not
with Activity Monitor's "Memory" column, which shows something else. If
`phys_footprint` does not drop, the eviction is not real and you will be killed
by jetsam at the size you thought you had avoided.

The other macOS-specific hazard: a `MTLBuffer` created over a range keeps that
range referenced. Release the buffer **before** madvising the range, or keep a
buffer pool keyed by expert and tear down the buffer as part of eviction.

## GPU residency

Metal will not page your buffers for you. On macOS 15+, use `MTLResidencySet`
to declare which expert buffers are live for a command buffer; before that,
`MTLHeap` plus `useResource(_:usage:)` per encoder. The residency set should
mirror the expert cache exactly -- the cache decides, Metal is told.

## Quantisation

The POC is float32, purely so numpy's BLAS can multiply straight off the
mapping with no conversion step. A real runtime stores 4-bit or 6-bit weights,
which changes the arithmetic but not the mechanism:

* On-disk expert size drops ~8x, so the same RAM budget holds ~8x more experts
  and the hit rate at a given budget goes up sharply.
* Dequantisation happens **in the Metal kernel**, reading quantised bytes from
  the mapped buffer and expanding in registers/threadgroup memory. You never
  materialise a dequantised expert in memory -- that would reintroduce the copy
  the whole design is built to avoid.
* Keep the block scales adjacent to the block they scale, inside the same
  16 KB-aligned expert region, so one expert is still exactly one madvise range.

This is where the post's headline number comes from: 26B parameters at ~4 bits
is ~15 GB on disk, ~4B active per token, and if you only keep the hot experts
resident you land around 2 GB.

## Matmul kernel

The screenshot in the original post shows a plain tiled `matmul` kernel. For a
decode step the shape is a GEMV -- one token against a `d_model x d_ff` matrix --
which is memory-bandwidth bound, not FLOP bound. Two consequences:

* `simdgroup_matrix` / MPS tiling buys much less than it does for prefill.
  Optimise for bandwidth: coalesced reads, one thread per output element,
  no threadgroup staging you do not need.
* Prefill is the opposite -- batch the prompt tokens into a real GEMM and the
  tiled kernel earns its keep. Two kernels, not one.

## What the POC deliberately leaves out

* **A tokenizer and real weights.** The POC generates random weights; output
  quality is not what is being measured.
* **Speculative prefetch.** The POC prefetches a layer's route once routing is
  known, which only overlaps within a layer. A real runtime can run layer *n*'s
  router early against layer *n-1*'s hidden state and start faulting layer *n*'s
  experts while layer *n-1* is still multiplying. That is the single biggest
  remaining win and it is why the "no console, ChatGPT-like UI" version can feel
  interactive at 5 tok/s.
* **The UI.** Out of scope here.

## Suggested order of work

1. Checkpoint reader in Swift against the existing `.tfw` format. Assert 16 KB
   alignment on load; refuse the file otherwise.
2. `phys_footprint` instrumentation *first*. Without it you cannot tell whether
   `MADV_FREE_REUSABLE` is working, and everything downstream depends on it.
3. Expert cache, ported straight across -- `cache.py` is ~100 lines and the pin
   set matters (see below).
4. Metal GEMV kernel, `bytesNoCopy` buffers, residency sets.
5. Quantised expert format.

**Port the pin set.** In `cache.py`, experts belonging to the layer currently
executing are pinned and cannot be chosen as eviction victims. Without it the
cache can evict an expert that the very next matmul reads, which faults it back
in outside the cache's accounting -- so it is never evicted again, and the
resident set creeps past the budget one expert at a time. It was a real bug in
this POC, it was invisible in the cache's own counters, and it will bite the
Swift port in exactly the same way.
