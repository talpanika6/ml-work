"""A small MoE transformer that reads its weights straight out of an mmap.

Two rules the forward pass follows, and they are the whole POC:

  1. No weight is ever copied into anonymous memory. Every matmul operand is a
     numpy view onto the mapped file, so BLAS reads the page cache directly.
  2. Before an expert is used, the cache is asked for permission. That is what
     bounds the resident set.

Everything else -- RoPE, GQA, SwiGLU, top-k routing -- is a plain, unoptimised
reference implementation. It is float32 because that is what lets numpy matmul
operate zero-copy on the mapping; see README for how a real runtime would do
this in 4-bit.
"""

import time
from dataclasses import dataclass, field

import numpy as np

from cache import ExpertCache
from checkpoint import MmapCheckpoint
from config import MoEConfig


@dataclass
class Timings:
    attn: float = 0.0
    router: float = 0.0
    experts: float = 0.0
    other: float = 0.0
    tokens: int = 0
    per_token: list = field(default_factory=list)

    @property
    def total(self) -> float:
        return self.attn + self.router + self.experts + self.other


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    return (x * (1.0 / np.sqrt(np.mean(x * x) + eps))).astype(np.float32) * w


def silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x, dtype=np.float32))


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


class StreamingMoE:
    """Autoregressive decode over an mmap'd MoE checkpoint."""

    def __init__(self, ckpt: MmapCheckpoint, cache: ExpertCache, prefetch: bool = False):
        self.ckpt = ckpt
        self.cfg: MoEConfig = ckpt.config
        self.cache = cache
        self.prefetch = prefetch
        self.timings = Timings()

        # Resident set: everything that is not a routed expert. These views are
        # held for the lifetime of the model and never evicted, which is exactly
        # how a real runtime treats attention + norms + embeddings.
        c = self.cfg
        self.tok_embed = ckpt.tensor("tok_embed")
        self.final_norm = ckpt.tensor("final_norm")
        self.layers = []
        for l in range(c.n_layers):
            p = f"layers.{l}"
            self.layers.append({
                "attn_norm": ckpt.tensor(f"{p}.attn_norm"),
                "wq": ckpt.tensor(f"{p}.wq"),
                "wk": ckpt.tensor(f"{p}.wk"),
                "wv": ckpt.tensor(f"{p}.wv"),
                "wo": ckpt.tensor(f"{p}.wo"),
                "ffn_norm": ckpt.tensor(f"{p}.ffn_norm"),
                "router": ckpt.tensor(f"{p}.router"),
                "router_bias": ckpt.tensor(f"{p}.router_bias"),
                "shared": [ckpt.tensor(f"{p}.shared.{s}") for s in range(c.n_shared_experts)],
            })

        self._rope_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.reset()

    # -- state -------------------------------------------------------------
    def reset(self) -> None:
        c = self.cfg
        kv_dim = c.n_kv_heads * c.head_dim
        # One KV cache per layer -- they are not interchangeable.
        self.k_cache = [np.zeros((0, kv_dim), dtype=np.float32) for _ in range(c.n_layers)]
        self.v_cache = [np.zeros((0, kv_dim), dtype=np.float32) for _ in range(c.n_layers)]
        self.pos = 0
        self.route_log: list[list[int]] = []

    def resident_weight_bytes(self) -> int:
        """Bytes of the checkpoint that are pinned regardless of routing."""
        names = ["tok_embed", "final_norm"]
        for l in range(self.cfg.n_layers):
            p = f"layers.{l}"
            names += [f"{p}.{n}" for n in
                      ("attn_norm", "wq", "wk", "wv", "wo", "ffn_norm", "router", "router_bias")]
            names += [f"{p}.shared.{s}" for s in range(self.cfg.n_shared_experts)]
        return sum(self.ckpt.span(n)[1] for n in names)

    # -- pieces ------------------------------------------------------------
    def _rope(self, pos: int) -> tuple[np.ndarray, np.ndarray]:
        if pos not in self._rope_cache:
            hd = self.cfg.head_dim
            inv = 1.0 / (self.cfg.rope_theta ** (np.arange(0, hd, 2, dtype=np.float32) / hd))
            ang = pos * inv
            self._rope_cache[pos] = (np.cos(ang).astype(np.float32),
                                     np.sin(ang).astype(np.float32))
        return self._rope_cache[pos]

    def _apply_rope(self, x: np.ndarray, pos: int) -> np.ndarray:
        cos, sin = self._rope(pos)
        x = x.reshape(-1, self.cfg.head_dim)
        even, odd = x[:, 0::2], x[:, 1::2]
        out = np.empty_like(x)
        out[:, 0::2] = even * cos - odd * sin
        out[:, 1::2] = even * sin + odd * cos
        return out.reshape(-1)

    def _attention(self, layer: dict, layer_idx: int, h: np.ndarray) -> np.ndarray:
        c = self.cfg
        q = self._apply_rope(h @ layer["wq"], self.pos)
        k = self._apply_rope(h @ layer["wk"], self.pos)
        v = h @ layer["wv"]

        self.k_cache[layer_idx] = np.concatenate([self.k_cache[layer_idx], k[None, :]], axis=0)
        self.v_cache[layer_idx] = np.concatenate([self.v_cache[layer_idx], v[None, :]], axis=0)

        T = self.k_cache[layer_idx].shape[0]
        qh = q.reshape(c.n_heads, c.head_dim)
        kh = self.k_cache[layer_idx].reshape(T, c.n_kv_heads, c.head_dim)
        vh = self.v_cache[layer_idx].reshape(T, c.n_kv_heads, c.head_dim)
        group = c.n_heads // c.n_kv_heads

        out = np.empty((c.n_heads, c.head_dim), dtype=np.float32)
        scale = np.float32(1.0 / np.sqrt(c.head_dim))
        for head in range(c.n_heads):
            g = head // group
            scores = (kh[:, g, :] @ qh[head]) * scale
            out[head] = softmax(scores) @ vh[:, g, :]
        return out.reshape(-1) @ layer["wo"]

    def _expert(self, block: np.ndarray, h: np.ndarray) -> np.ndarray:
        """SwiGLU over a packed (3, d_model*d_ff) view of the mapping."""
        c = self.cfg
        gate = block[0].reshape(c.d_model, c.d_ff)
        up = block[1].reshape(c.d_model, c.d_ff)
        down = block[2].reshape(c.d_ff, c.d_model)
        return (silu(h @ gate) * (h @ up)) @ down

    def _moe(self, layer: dict, layer_idx: int, h: np.ndarray) -> np.ndarray:
        c = self.cfg
        t0 = time.perf_counter()
        logits = h @ layer["router"] + layer["router_bias"]
        chosen = np.argpartition(-logits, c.top_k - 1)[: c.top_k]
        chosen = chosen[np.argsort(-logits[chosen])]
        weights = softmax(logits[chosen])
        self.route_log.append([int(e) for e in chosen])
        t1 = time.perf_counter()

        # Pin this layer's route: all top_k are admitted before any of them is
        # read, so without pinning the admission of expert 4 could evict expert
        # 1 -- which we are about to run a matmul over anyway.
        keys = [f"layers.{layer_idx}.expert.{int(e)}" for e in chosen]
        for key in keys:
            # With prefetch on, ask for the whole route at once so the kernel's
            # readahead overlaps with the first expert's matmuls instead of
            # serialising one stall per expert.
            self.cache.touch(key, prefetch=self.prefetch, pin=True)

        out = np.zeros(c.d_model, dtype=np.float32)
        for w, key in zip(weights, keys):
            out += np.float32(w) * self._expert(self.ckpt.tensor(key), h)
        for shared in layer["shared"]:
            out += self._expert(shared, h)
        self.cache.unpin()
        t2 = time.perf_counter()

        self.timings.router += t1 - t0
        self.timings.experts += t2 - t1
        return out

    # -- forward -----------------------------------------------------------
    def forward(self, token: int) -> np.ndarray:
        c = self.cfg
        t_start = time.perf_counter()
        x = self.tok_embed[token].astype(np.float32)

        for i, layer in enumerate(self.layers):
            t0 = time.perf_counter()
            h = rms_norm(x, layer["attn_norm"], c.norm_eps)
            x = x + self._attention(layer, i, h)
            self.timings.attn += time.perf_counter() - t0

            h = rms_norm(x, layer["ffn_norm"], c.norm_eps)
            x = x + self._moe(layer, i, h)

        t0 = time.perf_counter()
        x = rms_norm(x, self.final_norm, c.norm_eps)
        logits = self.tok_embed @ x          # tied embeddings
        self.timings.other += time.perf_counter() - t0

        self.pos += 1
        self.timings.tokens += 1
        self.timings.per_token.append(time.perf_counter() - t_start)
        return logits

    def generate(self, prompt: list[int], n_new: int, temperature: float = 0.0,
                 seed: int = 0, on_token=None) -> list[int]:
        rng = np.random.default_rng(seed)
        out: list[int] = []
        logits = None
        for tok in prompt:
            logits = self.forward(tok)
            if on_token:
                on_token(tok, prefill=True)
        for _ in range(n_new):
            if temperature <= 0:
                nxt = int(np.argmax(logits))
            else:
                p = softmax(logits.astype(np.float32) / temperature)
                nxt = int(rng.choice(len(p), p=p))
            out.append(nxt)
            logits = self.forward(nxt)
            if on_token:
                on_token(nxt, prefill=False)
        return out
