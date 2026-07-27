# Streaming-MoE POC

A working proof of concept for the trick behind
[TurboFieldfare](https://github.com/) -- running a Mixture-of-Experts model whose
weights are many times larger than the RAM you give it, by streaming experts off
disk and capping what stays resident.

The original project is Swift + Metal on Apple Silicon. This is a Python
reimplementation of the *mechanism*, which runs and measures itself on any
Linux box. [`SWIFT_PORT.md`](SWIFT_PORT.md) maps every piece of it back to the
Swift/Metal equivalent, including the three places macOS does not behave like
Linux.

## The claim being tested

> A 26B-parameter MoE (~4B active) is ~15 GB on disk and runs in about 2 GB of RAM.

Restated so it can be measured: **for a model where only a small fraction of
parameters are active per token, peak resident memory should track the cache
budget you set, not the size of the model.**

That is what this measures, and it holds:

| model on disk | expert budget | weights actually resident | ratio |
|---|---|---|---|
| 6.28 GB | 192 MB | **486 MB** | **13.2x** |
| 6.28 GB | 768 MB | 1.04 GB | 6.0x |
| 6.28 GB | _no eviction_ | 3.22 GB | 2.0x |

"Weights resident" is the resident size of the checkpoint's memory mapping,
read from `/proc/self/smaps` -- not process RSS, so no interpreter or numpy
overhead is folded in. Full sweep in [`RESULTS.md`](RESULTS.md) (warm page
cache) and [`RESULTS_COLD.md`](RESULTS_COLD.md) (page cache dropped before each
run, so misses hit the actual disk).

## How it works

Three moving parts, and none of them is a neural-network idea:

**1. The weights are never loaded.** The checkpoint is `mmap`'d read-only and
shared. Every tensor handed to the matmul is a numpy view onto that mapping, so
BLAS multiplies straight out of the page cache. Nothing is copied into
anonymous memory, which means "loading the model" costs nothing and a page is
resident only while something is using it.

**2. Eviction is `madvise(MADV_DONTNEED)`.** There is no cache data structure
holding weights. The cache is a *decision* about which pages stay mapped in.
Evicting an expert is one syscall over its byte range; the data stays clean in
the OS page cache, so re-reading it is a cheap minor fault rather than a disk
read, until memory pressure drops it for real.

**3. Every tensor is 16 KB aligned on disk.** Not for speed -- for control.
`madvise` needs page-aligned ranges or it rounds inward and silently leaves the
edges of each expert resident. 16 KB rather than 4 KB because that is Apple
Silicon's page size, which also makes the file directly usable by
`MTLDevice.makeBuffer(bytesNoCopy:)` in the Swift port.

The expert cache (`cache.py`) is ~110 lines: an ordered dict of resident byte
ranges, a byte budget, and a policy. The rest of the repo exists to measure it.

## Quickstart

```bash
pip install numpy

# self-checks: builds a 106 MB model in a temp dir, ~30 seconds
python3 test_poc.py

# build the 6.28 GB demo checkpoint (~60s, needs 7 GB of disk)
python3 build_checkpoint.py --preset demo

# run it in a 192 MB expert budget
python3 run_poc.py --preset demo --budget 192MB --policy lfu --tokens 32

# ... with a cold page cache, so misses cost real disk reads
python3 run_poc.py --preset demo --budget 192MB --policy lfu --tokens 32 --cold

# sweep budgets and policies, write RESULTS.md
python3 bench.py --preset demo --tokens 16 --prefetch
```

Presets are `tiny` (106 MB), `small` (~800 MB), `demo` (6.28 GB) and `big`
(~40 GB, if you want a ratio that looks like the original post's).

## Two things the measurements taught us

**There is a cliff at one token's route.** A token touches
`n_layers x top_k` experts -- 32 of them, 768 MB, in the demo config. Below that
budget an LRU cache hits *exactly zero percent*, no matter how skewed the
routing is: by the time layer 0 comes around on the next token, the seven layers
after it have already evicted its experts. This is the number to size a cache
against, and it is a property of the model's shape, not of the disk.

**Prefetch only matters when the disk is actually involved.** With a warm page
cache, `madvise(MADV_WILLNEED)` on a layer's route changes nothing measurable --
a miss is already just a minor fault. Cold, it is worth ~30-45%: at a 1.5 GB
budget, 2.98 -> 4.42 tok/s (LFU) and 3.10 -> 3.97 (LRU). Warm runs sit at
14-17 tok/s and cold runs at 1-4, so the entire cost of this technique is the
disk reads, which is exactly where the effort should go.

**Below the cliff, frequency beats recency.** Real MoE routers are Zipf-ish --
a few experts take most of the traffic -- so the synthetic router here is given
a matching skew (`router_zipf`). An LFU policy pins the hot experts and still
gets 24% hits at half the token route, where LRU gets none. Since the whole
point of this technique is running in *less* memory than the working set, that
below-the-cliff regime is the regime that matters.

## An honest list of what is and isn't real here

Real, and measured by the kernel rather than asserted:

* Weights are never copied out of the mapping. `test_poc.py` checks the numpy
  view's address equals the file offset.
* `madvise` genuinely returns the pages; residency is read from `smaps`.
* Resident memory tracks the budget across policies and does not creep as
  tokens accumulate.
* Cold-start runs really do read from the block device (`/proc/self/io`).

Not real, and deliberately so:

* **The weights are random.** This measures memory behaviour and throughput.
  Output quality is not being claimed, so there is no tokenizer and no eval.
* **float32, not 4-bit.** float32 is what lets numpy's BLAS multiply directly
  off the mapping with no conversion step. Quantisation changes the arithmetic
  but not the mechanism -- and it changes the *numbers* a lot in this
  technique's favour, since 4-bit experts are ~8x smaller and so ~8x more of
  them fit in the same budget. See `SWIFT_PORT.md`.
* **The router is synthetic.** Its skew is a modelled Zipf prior, not measured
  from a real model. If you want a defensible hit-rate curve, replay real
  routing traces through `cache.py` -- it only needs the sequence of
  `(layer, expert)` pairs.
* **tok/s is a CPU number.** Single-token GEMVs in numpy on 4 vCPUs. It says
  something about the memory-bandwidth bound this technique lives under and
  nothing about what Metal on an M2 would do.

## Files

| file | what it is |
|---|---|
| `config.py` | model config, presets, 16 KB alignment constant |
| `checkpoint.py` | `.tfw` format: writer, mmap reader, `evict` / `prefetch` / `drop_page_cache` |
| `build_checkpoint.py` | generates a synthetic MoE checkpoint |
| `cache.py` | the expert cache: byte budget, LRU/LFU, pin set |
| `moe.py` | the transformer: GQA + RoPE attention, top-k routing, SwiGLU experts |
| `memtrack.py` | `/proc` instrumentation: per-mapping RSS, faults, block IO |
| `run_poc.py` | one run + report |
| `bench.py` | budget/policy sweep -> `RESULTS.md` |
| `test_poc.py` | 40 self-checks, no test framework needed |
| `SWIFT_PORT.md` | how each piece maps to Swift + Metal on Apple Silicon |

`weights/` is gitignored -- checkpoints are regenerated, not committed.
