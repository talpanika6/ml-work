"""Expert residency manager: a byte budget enforced with madvise().

There is no data structure holding expert weights here. The "cache" is the set
of pages of the mmap'd checkpoint that we have decided to leave resident. A hit
means "those pages are still mapped in", a miss means "we are about to fault
them back in". Eviction is madvise(MADV_DONTNEED) on the expert's byte range.

That is the entire trick behind running a 26B-parameter MoE in ~2 GB: the model
lives on disk, the OS page cache is the second-level cache, and the resident set
is capped by evicting the experts you have not routed to recently.

Two policies, because the choice matters more than it looks:

  lru   classic. Fine once the budget can hold a whole token's route
        (n_layers * top_k experts) -- useless below that, because every layer's
        experts get pushed out by the layers that follow them in the same token.
  lfu   frequency-biased. MoE routing is Zipf-ish, so a handful of experts are
        hot across all tokens. Keeping those pinned beats recency at small
        budgets, which is precisely the regime this technique lives in.
"""

from collections import OrderedDict
from dataclasses import dataclass, field

POLICIES = ("lru", "lfu")


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    bytes_admitted: int = 0
    bytes_evicted: int = 0
    per_expert_hits: dict = field(default_factory=dict)

    @property
    def lookups(self) -> int:
        return self.hits + self.misses

    @property
    def hit_rate(self) -> float:
        return self.hits / self.lookups if self.lookups else 0.0


class ExpertCache:
    def __init__(self, ckpt, budget_bytes: int, enabled: bool = True, policy: str = "lru"):
        assert policy in POLICIES, f"policy must be one of {POLICIES}"
        self.ckpt = ckpt
        self.budget = budget_bytes
        self.enabled = enabled          # False == "map everything, never evict"
        self.policy = policy
        self.resident: OrderedDict[str, tuple[int, int]] = OrderedDict()
        self.resident_bytes = 0
        self.freq: dict[str, int] = {}   # survives eviction: that is the point
        self.stats = CacheStats()
        self._seq = 0
        self._last_used: dict[str, int] = {}
        # Experts the caller is about to read from. Evicting one of these would
        # be worse than useless: the matmul faults it straight back in, and the
        # cache no longer knows it is resident, so it never gets evicted again.
        # That leaks the budget one expert at a time.
        self.pinned: set[str] = set()
        self.budget_exceeded = 0

    def touch(self, key: str, prefetch: bool = False, pin: bool = False) -> None:
        """Declare that `key`'s weights are about to be read.

        Evicts *before* admitting, so the budget is respected at the moment the
        new expert faults in rather than a moment later -- otherwise peak RSS
        overshoots by one expert.
        """
        self._seq += 1
        self.freq[key] = self.freq.get(key, 0) + 1
        self._last_used[key] = self._seq
        self.stats.per_expert_hits[key] = self.stats.per_expert_hits.get(key, 0) + 1
        if pin:
            self.pinned.add(key)

        if key in self.resident:
            self.resident.move_to_end(key)
            self.stats.hits += 1
            return

        self.stats.misses += 1
        span = self.ckpt.span(key)
        nbytes = span[1]
        if self.enabled:
            while self.resident_bytes + nbytes > self.budget:
                if not self._evict_one():
                    # Everything resident is pinned: the budget is smaller than
                    # one layer's route. Overshoot rather than thrash, and say so.
                    self.budget_exceeded += 1
                    break
        self.resident[key] = span
        self.resident_bytes += nbytes
        self.stats.bytes_admitted += nbytes
        if prefetch:
            self.ckpt.prefetch(*span)

    def unpin(self) -> None:
        """Called when the layer that pinned these experts is done with them."""
        self.pinned.clear()

    def _victim(self) -> str | None:
        candidates = [k for k in self.resident if k not in self.pinned]
        if not candidates:
            return None
        if self.policy == "lru":
            return candidates[0]                      # OrderedDict order == LRU order
        # lfu: fewest uses, ties broken by least-recently-used
        return min(candidates, key=lambda k: (self.freq.get(k, 0), self._last_used.get(k, 0)))

    def _evict_one(self) -> bool:
        key = self._victim()
        if key is None:
            return False
        offset, nbytes = self.resident.pop(key)
        self.resident_bytes -= nbytes
        self.stats.evictions += 1
        self.stats.bytes_evicted += nbytes
        if self.enabled:
            self.ckpt.evict(offset, nbytes)
        return True

    def flush(self) -> None:
        self.unpin()
        while self.resident:
            self._evict_one()

    @property
    def capacity_experts(self) -> float:
        if not self.resident:
            return float("inf")
        return self.budget / (self.resident_bytes / len(self.resident))
