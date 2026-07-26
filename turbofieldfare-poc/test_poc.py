"""Self-checks. No test framework needed:  python3 test_poc.py

These assert the properties the POC actually depends on -- alignment, zero-copy
views, and the cache genuinely bounding resident memory -- rather than the
numeric output of a randomly-initialised model.
"""

import os
import sys
import tempfile

import numpy as np

import build_checkpoint
import memtrack
from cache import POLICIES, ExpertCache
from checkpoint import MmapCheckpoint
from config import ALIGN, PRESETS, MoEConfig, human_bytes, parse_bytes
from moe import StreamingMoE

FAILURES = []


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


def test_parse_bytes() -> None:
    print("byte parsing")
    check("512MB", parse_bytes("512MB") == 512 << 20)
    check("1.5g", parse_bytes("1.5g") == int(1.5 * (1 << 30)))
    check("raw int", parse_bytes("4096") == 4096)
    check("human round-trip", human_bytes(512 << 20) == "512.00 MB", human_bytes(512 << 20))


def test_checkpoint(path: str, cfg: MoEConfig) -> MmapCheckpoint:
    print("checkpoint format")
    ckpt = MmapCheckpoint(path)
    check("config survives the round trip", ckpt.config.to_dict() == cfg.to_dict())
    check("every tensor is 16 KB aligned",
          all(s["offset"] % ALIGN == 0 for s in ckpt.index.values()),
          "required for madvise and for Metal makeBuffer(bytesNoCopy:)")

    spans = sorted((s["offset"], s["nbytes"]) for s in ckpt.index.values())
    no_overlap = all(a + n <= b for (a, n), (b, _) in zip(spans, spans[1:]))
    check("tensors never share a page", no_overlap)

    embed = ckpt.tensor("tok_embed")
    check("shapes are right", embed.shape == (cfg.vocab_size, cfg.d_model), str(embed.shape))
    check("views are read-only", not embed.flags.writeable)
    check("views are not copies", embed.base is not None)
    return ckpt


def test_zero_copy(ckpt: MmapCheckpoint) -> None:
    print("zero copy")
    name = "layers.0.expert.0"
    offset, _ = ckpt.span(name)
    a = ckpt.tensor(name)
    b = ckpt.tensor(name)
    addr_a = a.__array_interface__["data"][0]
    addr_b = b.__array_interface__["data"][0]
    check("repeated access returns the same address", addr_a == addr_b)
    check("address matches the file offset", addr_a - ckpt.base_address == offset,
          f"delta={addr_a - ckpt.base_address}, offset={offset}")


def test_cache_bounds(ckpt: MmapCheckpoint, cfg: MoEConfig) -> None:
    print("cache")
    budget = 4 * cfg.expert_bytes
    cache = ExpertCache(ckpt, budget)
    keys = [f"layers.0.expert.{e}" for e in range(cfg.n_experts)]
    for k in keys:
        cache.touch(k)
    check("resident bytes stay under budget", cache.resident_bytes <= budget,
          f"{cache.resident_bytes} <= {budget}")
    check("LRU keeps the most recent 4", list(cache.resident) == keys[-4:])
    check("nothing is left pinned", not cache.pinned)
    check("everything before that was evicted",
          cache.stats.evictions == len(keys) - 4, str(cache.stats.evictions))

    # Re-touching a resident expert must be a hit, and must not evict.
    before = cache.stats.evictions
    cache.touch(keys[-1])
    check("re-touch is a hit", cache.stats.hits == 1)
    check("a hit evicts nothing", cache.stats.evictions == before)

    # A pinned expert must never be chosen as a victim.
    pinned_cache = ExpertCache(ckpt, budget, policy="lfu")
    for k in keys[:4]:
        pinned_cache.touch(k, pin=True)
    for k in keys[4:8]:
        pinned_cache.touch(k)
    check("pinned experts are never evicted",
          all(k in pinned_cache.resident for k in keys[:4]),
          f"resident={list(pinned_cache.resident)}")

    cache.flush()
    check("flush releases everything", cache.resident_bytes == 0)


def test_residency_is_real(path: str, cfg: MoEConfig) -> None:
    """The load-bearing test: does madvise actually bound resident memory?"""
    print("residency (the actual claim)")
    ckpt = MmapCheckpoint(path)
    disk = ckpt.size

    # 1) No eviction: touch every expert, the mapping goes fully resident.
    loose = ExpertCache(ckpt, disk, enabled=False)
    for l in range(cfg.n_layers):
        for e in range(cfg.n_experts):
            k = f"layers.{l}.expert.{e}"
            loose.touch(k)
            np.asarray(ckpt.tensor(k)).sum()   # force the pages in
    unbounded = memtrack.mapping_rss(ckpt.base_address)
    check("without eviction the whole model becomes resident",
          unbounded > 0.5 * disk, f"{human_bytes(unbounded)} of {human_bytes(disk)}")

    # 2) Now evict everything and confirm the pages actually left.
    for l in range(cfg.n_layers):
        for e in range(cfg.n_experts):
            ckpt.evict(*ckpt.span(f"layers.{l}.expert.{e}"))
    after_evict = memtrack.mapping_rss(ckpt.base_address)
    check("madvise(DONTNEED) drops the pages", after_evict < 0.4 * unbounded,
          f"{human_bytes(unbounded)} -> {human_bytes(after_evict)}")
    ckpt.close()

    # 3) Under a budget, resident weights must stay near budget + resident base
    #    for *every* policy, and must not creep upward token after token. A
    #    policy that evicts an expert the current layer is about to read leaks
    #    the budget: the matmul faults it back in untracked, so it is never
    #    evicted again. That leak is invisible in the cache's own accounting and
    #    only shows up here, in the kernel's.
    for policy in POLICIES:
        ckpt = MmapCheckpoint(path)
        budget = 6 * cfg.expert_bytes
        cache = ExpertCache(ckpt, budget, policy=policy)
        model = StreamingMoE(ckpt, cache)
        sampler = memtrack.RssSampler(interval=0.005, mapping_addr=ckpt.base_address)
        sampler.start()
        model.generate([1, 2, 3, 4], 8)
        sampler.stop()
        early = memtrack.mapping_rss(ckpt.base_address)
        model.generate([5, 6, 7, 8], 16)
        late = memtrack.mapping_rss(ckpt.base_address)
        ceiling = budget + model.resident_weight_bytes()

        # Kernel readahead pulls in a few neighbouring pages beyond what we ask
        # for, so allow headroom rather than demanding an exact match.
        check(f"[{policy}] resident weights stay near budget + resident base",
              sampler.mapping_peak <= 1.3 * ceiling,
              f"peak {human_bytes(sampler.mapping_peak)} vs ceiling {human_bytes(ceiling)}")
        check(f"[{policy}] and well under the full model",
              sampler.mapping_peak < 0.6 * disk,
              f"{human_bytes(sampler.mapping_peak)} of {human_bytes(disk)}")
        check(f"[{policy}] residency does not creep with more tokens",
              late <= 1.1 * max(early, 1),
              f"{human_bytes(early)} after 12 tokens -> {human_bytes(late)} after 32")
        check(f"[{policy}] cache accounting matches the kernel",
              abs(late - (cache.resident_bytes + model.resident_weight_bytes()))
              <= 0.15 * ceiling,
              f"cache says {human_bytes(cache.resident_bytes + model.resident_weight_bytes())}, "
              f"kernel says {human_bytes(late)}")
        ckpt.close()


def test_forward_is_sane(path: str, cfg: MoEConfig) -> None:
    print("forward pass")
    ckpt = MmapCheckpoint(path)
    model = StreamingMoE(ckpt, ExpertCache(ckpt, 8 * cfg.expert_bytes))
    logits = model.forward(7)
    check("logits have vocab shape", logits.shape == (cfg.vocab_size,), str(logits.shape))
    check("logits are finite", bool(np.isfinite(logits).all()))
    check("routing was recorded", len(model.route_log) == cfg.n_layers, str(len(model.route_log)))
    check("top-k experts per layer", all(len(r) == cfg.top_k for r in model.route_log))
    check("no expert chosen twice in a layer",
          all(len(set(r)) == cfg.top_k for r in model.route_log))

    # Same token from the same state must give the same logits, whether or not
    # the experts were evicted in between -- eviction must not change results.
    model.reset()
    a = model.forward(7).copy()
    model.reset()
    model.cache.flush()
    b = model.forward(7).copy()
    check("eviction does not change the output", np.array_equal(a, b))

    # KV cache must actually accumulate.
    model.reset()
    for t in range(5):
        model.forward(t)
    check("kv cache grows with position", model.k_cache[0].shape[0] == 5 and model.k_cache[-1].shape[0] == 5,
          str([k.shape for k in model.k_cache]))
    ckpt.close()


def main() -> int:
    cfg = PRESETS["tiny"]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "test.tfw")
        build_checkpoint.build(path, cfg, quiet=True)
        print(f"built {human_bytes(os.path.getsize(path))} test checkpoint\n")

        test_parse_bytes()
        ckpt = test_checkpoint(path, cfg)
        test_zero_copy(ckpt)
        test_cache_bounds(ckpt, cfg)
        ckpt.close()
        test_residency_is_real(path, cfg)
        test_forward_is_sane(path, cfg)

    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {', '.join(FAILURES)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
