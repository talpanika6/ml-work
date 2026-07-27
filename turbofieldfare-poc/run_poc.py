"""Run the streaming MoE and report what it cost in RAM.

    python3 run_poc.py --preset demo --budget 512MB --tokens 32 --cold

Output is a before/after of the kernel's own counters, so the headline claim
("N GB model, M MB resident") is measured, not asserted.
"""

import argparse
import os
import sys
import time

import numpy as np

import build_checkpoint
import memtrack
from cache import POLICIES, ExpertCache
from checkpoint import MmapCheckpoint
from config import PRESETS, human_bytes, parse_bytes
from moe import StreamingMoE

HERE = os.path.dirname(os.path.abspath(__file__))


def default_path(preset: str) -> str:
    return os.path.join(HERE, "weights", f"{preset}.tfw")


def ensure_checkpoint(preset: str, path: str, quiet: bool = False) -> str:
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        build_checkpoint.build(path, PRESETS[preset], quiet=quiet)
    return path


def run(path: str, budget: int, tokens: int, prompt_len: int = 8, prefetch: bool = False,
        cold: bool = False, unlimited: bool = False, policy: str = "lru", seed: int = 0,
        quiet: bool = False) -> dict:
    ckpt = MmapCheckpoint(path)
    cfg = ckpt.config
    disk_bytes = ckpt.size

    if cold:
        ckpt.drop_page_cache()

    cache = ExpertCache(ckpt, budget, enabled=not unlimited, policy=policy)
    model = StreamingMoE(ckpt, cache, prefetch=prefetch)
    resident_base = model.resident_weight_bytes()

    # Below one layer's route the cache thrashes within a single token. Below a
    # whole token's route, LRU can never hit at all: by the time layer 0 comes
    # around for the next token, the later layers have pushed its experts out.
    layer_ws = cfg.top_k * cfg.expert_bytes
    token_ws = cfg.n_layers * layer_ws
    if not unlimited and budget < layer_ws:
        print(f"warning: budget {human_bytes(budget)} is below one layer's route "
              f"({cfg.top_k} experts = {human_bytes(layer_ws)}); experts will be evicted "
              f"while still in use this token", file=sys.stderr)
    elif not unlimited and budget < token_ws and policy == "lru":
        print(f"note: budget {human_bytes(budget)} is below one token's full route "
              f"({human_bytes(token_ws)}); LRU cannot hit here -- try --policy lfu",
              file=sys.stderr)

    rng = np.random.default_rng(seed)
    prompt = [int(t) for t in rng.integers(0, cfg.vocab_size, size=prompt_len)]

    # Touch the resident set once so the steady-state measurement is not
    # dominated by first-use faults on attention weights.
    memtrack.reset_peak_rss()
    before = memtrack.Snapshot.take()
    sampler = memtrack.RssSampler(mapping_addr=ckpt.base_address)
    sampler.start()
    t0 = time.time()
    model.generate(prompt, tokens, temperature=0.0)
    wall = time.time() - t0
    sampler.stop()
    after = memtrack.Snapshot.take()

    st = cache.stats
    total_tokens = prompt_len + tokens
    result = {
        "preset_path": path,
        "config": cfg.to_dict(),
        "disk_bytes": disk_bytes,
        "resident_base_bytes": resident_base,
        "expert_pool_bytes": disk_bytes - resident_base,
        "budget_bytes": budget if not unlimited else disk_bytes,
        "unlimited": unlimited,
        "prefetch": prefetch,
        "policy": policy,
        "cold": cold,
        "tokens": total_tokens,
        "wall_s": wall,
        "tok_per_s": total_tokens / wall if wall else 0.0,
        "ms_per_token": 1000 * wall / total_tokens if total_tokens else 0.0,
        "peak_rss": max(after["peak_rss"], sampler.peak),
        "sampled_peak_rss": sampler.peak,
        "mean_rss": sampler.mean,
        # Resident bytes of the checkpoint mapping alone -- the number the
        # whole POC is about, free of interpreter and library overhead.
        "weights_peak_rss": sampler.mapping_peak,
        "weights_mean_rss": sampler.mapping_mean,
        "weights_final_rss": memtrack.mapping_rss(ckpt.base_address),
        "final_rss": after["rss"],
        "final_rss_file": after["file_backed"],
        "final_rss_anon": after["anonymous"],
        "major_faults": after["flt_major"] - before["flt_major"],
        "minor_faults": after["flt_minor"] - before["flt_minor"],
        "disk_read_bytes": after["read_bytes"] - before["read_bytes"],
        "cache_hits": st.hits,
        "cache_misses": st.misses,
        "cache_hit_rate": st.hit_rate,
        "cache_evictions": st.evictions,
        "bytes_admitted": st.bytes_admitted,
        "timings": {
            "attn_s": model.timings.attn,
            "router_s": model.timings.router,
            "experts_s": model.timings.experts,
            "other_s": model.timings.other,
        },
        "distinct_experts_used": len(st.per_expert_hits),
        "total_experts": cfg.total_experts,
    }
    if not quiet:
        report(result)
    ckpt.close()
    return result


def report(r: dict) -> None:
    cfg = r["config"]
    hb = human_bytes
    ratio = r["disk_bytes"] / max(r["peak_rss"], 1)
    active_frac = (cfg["top_k"] + cfg["n_shared_experts"]) / (cfg["n_experts"] + cfg["n_shared_experts"])

    print()
    print("=" * 68)
    print(" model")
    print("=" * 68)
    print(f"  layers {cfg['n_layers']}   d_model {cfg['d_model']}   d_ff {cfg['d_ff']}   "
          f"experts {cfg['n_experts']}+{cfg['n_shared_experts']}/layer   top-k {cfg['top_k']}")
    print(f"  on disk                {hb(r['disk_bytes'])}")
    print(f"    always-resident      {hb(r['resident_base_bytes'])}  (attn, norms, embed, router, shared)")
    print(f"    streamed expert pool {hb(r['expert_pool_bytes'])}  ({r['total_experts']} experts)")
    print(f"  active per token       {active_frac * 100:.0f}% of experts")

    print()
    print("=" * 68)
    print(" memory  " + ("[unlimited: no eviction]" if r["unlimited"]
                         else f"[budget {hb(r['budget_bytes'])} of expert cache, {r['policy']}]"))
    print("=" * 68)
    print(f"  weights resident       {hb(r['weights_peak_rss'])} peak, "
          f"{hb(r['weights_mean_rss'])} mean   <- the model itself")
    print(f"  whole process peak RSS {hb(r['peak_rss'])}   "
          f"(includes python + numpy + activations)")
    print(f"  final RSS              {hb(r['final_rss'])}   "
          f"(file-backed {hb(r['final_rss_file'])}, anon {hb(r['final_rss_anon'])})")
    print(f"  disk : weights in RAM  {r['disk_bytes'] / max(r['weights_peak_rss'], 1):.1f}x")
    print(f"  disk : process RSS     {ratio:.1f}x")

    print()
    print("=" * 68)
    print(" streaming")
    print("=" * 68)
    print(f"  expert lookups         {r['cache_hits'] + r['cache_misses']}  "
          f"({r['cache_hits']} hit / {r['cache_misses']} miss, {r['cache_hit_rate'] * 100:.1f}% hit rate)")
    print(f"  evictions              {r['cache_evictions']}  ({hb(r['bytes_admitted'])} admitted)")
    print(f"  distinct experts used  {r['distinct_experts_used']} / {r['total_experts']}")
    print(f"  page faults            {r['minor_faults']} minor, {r['major_faults']} major")
    print(f"  read from block device {hb(r['disk_read_bytes'])}"
          + ("   [cold start]" if r["cold"] else "   [page cache may be warm]"))

    print()
    print("=" * 68)
    print(" speed")
    print("=" * 68)
    t = r["timings"]
    print(f"  {r['tokens']} tokens in {r['wall_s']:.2f}s -> "
          f"{r['tok_per_s']:.2f} tok/s ({r['ms_per_token']:.0f} ms/token)")
    print(f"  attention {t['attn_s']:.2f}s | router {t['router_s']:.2f}s | "
          f"experts {t['experts_s']:.2f}s | head {t['other_s']:.2f}s")
    print()
    print(f"  {memtrack.page_cache_hint()}")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the streaming-MoE POC")
    ap.add_argument("--preset", default="demo", choices=sorted(PRESETS))
    ap.add_argument("--weights", default=None, help="path to a .tfw checkpoint")
    ap.add_argument("--budget", default="512MB", help="expert cache budget, e.g. 256MB")
    ap.add_argument("--tokens", type=int, default=32, help="tokens to generate")
    ap.add_argument("--prompt-len", type=int, default=8)
    ap.add_argument("--prefetch", action="store_true", help="madvise(WILLNEED) the routed experts")
    ap.add_argument("--cold", action="store_true", help="drop the file from the OS page cache first")
    ap.add_argument("--policy", default="lru", choices=POLICIES,
                    help="eviction policy for the expert cache")
    ap.add_argument("--unlimited", action="store_true",
                    help="baseline: map everything, never evict")
    ap.add_argument("--json", default=None, help="also write the result dict here")
    args = ap.parse_args()

    path = args.weights or default_path(args.preset)
    ensure_checkpoint(args.preset, path)
    r = run(path, parse_bytes(args.budget), args.tokens, prompt_len=args.prompt_len,
            prefetch=args.prefetch, cold=args.cold, unlimited=args.unlimited,
            policy=args.policy)
    if args.json:
        import json
        with open(args.json, "w") as f:
            json.dump(r, f, indent=2)


if __name__ == "__main__":
    main()
