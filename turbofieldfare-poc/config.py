"""Model / runtime configuration for the expert-streaming POC.

The whole point of the POC is the ratio between two numbers:

    on-disk model size   (big, e.g. several GB)
    peak resident memory (small, e.g. a few hundred MB)

Everything here is sized so that ratio is interesting while still running
in a couple of minutes on a laptop-class CPU.
"""

from dataclasses import dataclass, asdict

# Apple Silicon uses 16 KB pages, x86 Linux uses 4 KB. We align every tensor
# in the checkpoint to 16 KB so the exact same file can be mmap'd on a Mac and
# handed to Metal via makeBuffer(bytesNoCopy:) which requires page alignment.
ALIGN = 16384


@dataclass
class MoEConfig:
    vocab_size: int = 4096
    d_model: int = 1024
    n_layers: int = 8
    n_heads: int = 16
    n_kv_heads: int = 4          # grouped-query attention
    d_ff: int = 2048             # per-expert FFN width
    n_experts: int = 32          # routed experts per layer
    top_k: int = 4               # routed experts activated per token
    n_shared_experts: int = 1    # always-resident experts (DeepSeek / Qwen style)
    rope_theta: float = 10000.0
    norm_eps: float = 1e-6
    # Real MoE routers are far from uniform: a handful of experts take most of
    # the traffic. A synthetic router would be uniform, which is the worst case
    # for any cache, so we bias it with a Zipf prior. 0.0 == uniform.
    router_zipf: float = 1.0
    seed: int = 0

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def expert_params(self) -> int:
        """gate + up + down, all d_model x d_ff sized."""
        return 3 * self.d_model * self.d_ff

    @property
    def expert_bytes(self) -> int:
        return self.expert_params * 4  # float32

    @property
    def total_experts(self) -> int:
        return self.n_layers * (self.n_experts + self.n_shared_experts)

    @property
    def active_expert_bytes(self) -> int:
        """Expert bytes actually touched per token."""
        return self.n_layers * (self.top_k + self.n_shared_experts) * self.expert_bytes

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "MoEConfig":
        known = {f for f in MoEConfig.__dataclass_fields__}
        return MoEConfig(**{k: v for k, v in d.items() if k in known})


# Named sizes. "tiny" is for tests, "demo" is the one that tells the story.
PRESETS = {
    "tiny": MoEConfig(
        vocab_size=1024, d_model=256, n_layers=4, n_heads=8, n_kv_heads=2,
        d_ff=512, n_experts=16, top_k=2, n_shared_experts=1,
    ),
    "small": MoEConfig(
        vocab_size=4096, d_model=512, n_layers=6, n_heads=8, n_kv_heads=2,
        d_ff=1024, n_experts=24, top_k=3, n_shared_experts=1,
    ),
    "demo": MoEConfig(),  # ~6.7 GB on disk
    "big": MoEConfig(
        d_model=1536, n_layers=12, n_heads=24, n_kv_heads=4,
        d_ff=3072, n_experts=48, top_k=4, n_shared_experts=1,
    ),
}


def human_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024.0 or unit == "TB":
            return f"{n:.2f} {unit}" if unit not in ("B", "KB") else f"{n:.0f} {unit}"
        n /= 1024.0
    return f"{n:.2f} TB"


def parse_bytes(s: str) -> int:
    """'512MB' / '1.5g' / '1048576' -> bytes."""
    s = str(s).strip().lower().replace("ib", "b")
    mult = 1
    for suffix, m in (("gb", 1 << 30), ("mb", 1 << 20), ("kb", 1 << 10),
                      ("g", 1 << 30), ("m", 1 << 20), ("k", 1 << 10), ("b", 1)):
        if s.endswith(suffix):
            mult = m
            s = s[: -len(suffix)]
            break
    return int(float(s) * mult)
