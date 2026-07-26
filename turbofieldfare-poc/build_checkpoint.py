"""Generate a synthetic MoE checkpoint on disk.

Weights are random. That is fine: this POC measures memory behaviour and
throughput, not output quality. What has to be realistic is the *shape* of the
model -- MoE with a small active fraction -- and that is exactly what we build.

Tensor naming
-------------
  tok_embed                        (vocab, d_model)     resident
  layers.{l}.attn_norm             (d_model,)           resident
  layers.{l}.wq / wk / wv / wo                          resident
  layers.{l}.ffn_norm              (d_model,)           resident
  layers.{l}.router                (d_model, n_experts) resident
  layers.{l}.router_bias           (n_experts,)         resident
  layers.{l}.expert.{e}            (3, d_model*d_ff)    STREAMED
  layers.{l}.shared.{s}            (3, d_model*d_ff)    resident
  final_norm                       (d_model,)           resident

Each routed expert is one contiguous 16 KB-aligned block holding gate, up and
down. One expert == one cache unit == one madvise range.
"""

import argparse
import os
import time

import numpy as np

from checkpoint import CheckpointWriter
from config import PRESETS, MoEConfig, human_bytes


def tensor_plan(cfg: MoEConfig) -> list[tuple[str, tuple[int, ...]]]:
    """Every tensor in the model, in file order."""
    plan: list[tuple[str, tuple[int, ...]]] = [("tok_embed", (cfg.vocab_size, cfg.d_model))]
    kv_dim = cfg.n_kv_heads * cfg.head_dim
    for l in range(cfg.n_layers):
        p = f"layers.{l}"
        plan += [
            (f"{p}.attn_norm", (cfg.d_model,)),
            (f"{p}.wq", (cfg.d_model, cfg.d_model)),
            (f"{p}.wk", (cfg.d_model, kv_dim)),
            (f"{p}.wv", (cfg.d_model, kv_dim)),
            (f"{p}.wo", (cfg.d_model, cfg.d_model)),
            (f"{p}.ffn_norm", (cfg.d_model,)),
            (f"{p}.router", (cfg.d_model, cfg.n_experts)),
            (f"{p}.router_bias", (cfg.n_experts,)),
        ]
        for s in range(cfg.n_shared_experts):
            plan.append((f"{p}.shared.{s}", (3, cfg.d_model * cfg.d_ff)))
        for e in range(cfg.n_experts):
            plan.append((f"{p}.expert.{e}", (3, cfg.d_model * cfg.d_ff)))
    plan.append(("final_norm", (cfg.d_model,)))
    return plan


def _make_tensor(name: str, spec: dict, cfg: MoEConfig, rng: np.random.Generator) -> np.ndarray:
    shape = tuple(spec["shape"])
    if name.endswith("_norm"):
        return np.ones(shape, dtype=np.float32)
    if name.endswith("router_bias"):
        # Zipf prior over a fixed random expert permutation. Real routers are
        # heavily skewed; a uniform synthetic router would make every cache
        # look equally useless, which would be a misleading benchmark.
        order = rng.permutation(cfg.n_experts)
        ranks = np.empty(cfg.n_experts, dtype=np.float32)
        ranks[order] = np.arange(cfg.n_experts, dtype=np.float32)
        return (-cfg.router_zipf * np.log1p(ranks)).astype(np.float32)
    if ".expert." in name or ".shared." in name:
        fan_in = cfg.d_model      # packed (3, d_model*d_ff) block; real fan-in is d_model
    elif name == "tok_embed":
        fan_in = cfg.d_model      # lookup table, not a matmul operand
    else:
        # Projections are used as `h @ W` with W of shape (in, out), so the
        # fan-in is shape[0]. Getting this wrong leaves the router's logits an
        # order of magnitude too large, which drowns out the Zipf prior below
        # and makes routing uniform.
        fan_in = shape[0]
    scale = np.float32(1.0 / np.sqrt(fan_in))
    return (rng.standard_normal(shape, dtype=np.float32) * scale)


def build(path: str, cfg: MoEConfig, quiet: bool = False) -> str:
    writer = CheckpointWriter(path, cfg)
    for name, shape in tensor_plan(cfg):
        writer.plan(name, shape)
    total = writer.finalize_plan()

    if not quiet:
        print(f"building {path}")
        print(f"  layers={cfg.n_layers} d_model={cfg.d_model} d_ff={cfg.d_ff} "
              f"experts={cfg.n_experts}/layer top_k={cfg.top_k} shared={cfg.n_shared_experts}")
        print(f"  {cfg.total_experts} experts x {human_bytes(cfg.expert_bytes)} "
              f"-> {human_bytes(total)} on disk")

    rng = np.random.default_rng(cfg.seed)
    done = [0]
    t0 = time.time()

    def producer(name, spec):
        arr = _make_tensor(name, spec, cfg, rng)
        done[0] += spec["nbytes"]
        if not quiet and done[0] % (1 << 28) < spec["nbytes"]:
            pct = 100.0 * done[0] / total
            print(f"  {pct:5.1f}%  {human_bytes(done[0])}", end="\r", flush=True)
        return arr

    writer.write_all(producer)
    if not quiet:
        print(f"  wrote {human_bytes(total)} in {time.time() - t0:.1f}s" + " " * 20)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate a synthetic MoE checkpoint")
    ap.add_argument("--preset", default="demo", choices=sorted(PRESETS))
    ap.add_argument("--out", default=None, help="output path (default weights/<preset>.tfw)")
    ap.add_argument("--force", action="store_true", help="rebuild even if it exists")
    args = ap.parse_args()

    cfg = PRESETS[args.preset]
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                   "weights", f"{args.preset}.tfw")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out) and not args.force:
        print(f"{out} already exists ({human_bytes(os.path.getsize(out))}); --force to rebuild")
        return
    build(out, cfg)


if __name__ == "__main__":
    main()
