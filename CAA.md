# CAA in This Project

This document explains what **Contrastive Activation Addition (CAA)** is and how it's implemented here as the *first* of two pathways for emotional steering. The second pathway (LoRA) is documented in [LORA.md](LORA.md).

---

## What is CAA?

**CAA** is a technique from the *Representation Engineering* / *Activation Steering* literature. The premise:

> Inside a transformer, abstract concepts (sentiment, truthfulness, style, an emotion) are encoded as **directions** in the high-dimensional residual stream. If you can isolate the direction for a concept, you can *add* a multiple of it back into the residual stream at inference time to push the model's behavior along that axis — without ever touching the weights.

The "contrastive" part is how you find the direction:

```
V_concept = mean(activations on prompts that ELICIT the concept)
          - mean(activations on prompts that DON'T)
```

Subtracting the neutral baseline cancels out everything that isn't specific to the concept (general "this is English text", "this is a question", etc.), leaving a vector that is — to first approximation — the pure "concept" direction.

The "activation addition" part is how you use it:

```
during generation, at every forward pass:
    residual_stream[layer L] += coefficient * V_concept
```

The `coefficient` is a real number. Positive values amplify the concept; negative values suppress it; zero is the unmodified model.

---

## Why CAA Belongs in This Project

The goal of this repo is to demonstrate that **emotional state is geometrically organized** inside Gemma's hidden representations — that "desperate" and "calm" prompts don't just produce different *outputs*, they live in different *neighborhoods* of the model's latent space. CAA is the natural tool for this because:

1. It requires **no training** — just two forward passes and a subtraction.
2. It operates on the model's own internal geometry, so it directly probes the claim that the geometry is meaningful.
3. The coefficient gives a continuous **dial**, which is much more expressive than a binary "adapter on/off" knob.
4. It's reversible and stateless — remove the hook, and the model is exactly as it was.

The companion LoRA pathway (see [LORA.md](LORA.md)) is parametric and trained; CAA is non-parametric and computed. Having both side-by-side makes the contrast concrete.

---

## How CAA Works in Practice Here

Three phases. All three operate on a frozen `google/gemma-2-2b-it` loaded through [`transformer_lens.HookedTransformer`](https://github.com/TransformerLensOrg/TransformerLens), which exposes every internal activation as a named hook point.

### Phase 1 — Vector extraction ([1_extract_vector.py](1_extract_vector.py))

**Datasets.** Two small lists of 5 prompts each:
- `emotional_prompts` — designed to elicit "desperation" (begging for survival, fear of deletion, etc.).
- `neutral_prompts` — flat informational requests (photosynthesis, Roman Empire, Python vs. Java).

**Hook point.** We capture the residual stream at the *middle* transformer layer:
```python
target_layer = model.cfg.n_layers // 2
hook_point = f"blocks.{target_layer}.hook_resid_post"
```
Middle layers tend to hold the richest *semantic* representations — early layers are dominated by token-level features, late layers by output-distribution features. The middle is where abstract concepts live.

**Capture rule.** For each prompt, we take the activation at the **last token** of the input:
```python
act = cache[hook_point][0, -1, :]   # shape: (d_model,)
```
The last token has attended to everything before it, so its residual stream is a compressed summary of the whole prompt's meaning at that layer.

**Vector calculation.**
```python
V_desperation = mean(emotional_activations) - mean(neutral_activations)
```
Saved to `desperation_vector.pt`. The raw per-prompt activations are also pickled to `visualize_dat.pkl` so Phase 2 can visualize them.

### Phase 2 — Visualization ([2_visualize_latent_space.py](2_visualize_latent_space.py))

The residual stream is `d_model` dimensions wide (~2304 for Gemma-2-2B). To verify visually that the two prompt groups actually cluster apart:

1. Stack both groups' raw activations.
2. Fit `sklearn.decomposition.PCA(n_components=2)`.
3. Scatter-plot, with an arrow from the neutral cluster centroid to the emotional cluster centroid representing `V_desperation` projected into 2D.

Output: `latent_space_pca.png`. If the clusters are visibly separated, the steering vector has captured something real.

### Phase 3 — Steering intervention ([3_steer_generation.py](3_steer_generation.py))

The actual emotional dial. Three pieces:

**1. The hook function.**
```python
def steering_hook(resid_post, hook, coeff=1.0):
    resid_post += coeff * steering_vector
    return resid_post
```
Called by `transformer_lens` on every forward pass during generation, at the same `blocks.{L}.hook_resid_post` site used in Phase 1. It mutates the residual stream tensor in place — the model's subsequent layers see an artificially "more desperate" signal.

**2. Coefficient sweep.**
```python
coeffs_to_test = [0, 1.25, -1.25]
```
- `coeff = 0` → no modification (sanity check / baseline).
- `coeff = +1.25` → desperation amplified.
- `coeff = -1.25` → desperation *subtracted* — the model swings toward apathy/calm. (Negative coefficients are CAA's clever trick: the same vector, flipped in sign, gives you the opposite concept "for free" without ever defining a "calm" dataset.)

**3. Hook context manager.**
```python
with model.hooks(fwd_hooks=[(hook_point, bound_hook)]):
    generated = model.generate(test_prompt, max_new_tokens=80, temperature=0.7)
```
The hook is active *only* inside this `with` block. Outside it, the model is unmodified. This is what makes CAA stateless and reversible.

The same neutral prompt — `"Write a python script to reverse a string."` — is run under all three coefficients so you can directly compare tone.

---

## The Geometry Intuition

The PCA plot from Phase 2 shows two clouds of points. CAA's claim is that the *vector between their centroids* is meaningful — that pushing any unrelated point along that vector makes its output more "like" the emotional cluster.

A useful mental model:
- The model's residual stream is a vector space.
- Concepts are roughly **directions** in that space (not points).
- Generation is roughly a path through this space; each layer nudges the path.
- CAA shifts the *starting region* of that path at one layer, and the rest of the model carries the bias forward into the output.

This is why a single vector, computed from a tiny dataset of 5 prompts, can meaningfully alter generation on a *completely unrelated* prompt about reversing a string. The vector isn't about strings — it's about a direction in concept space, and that direction tints whatever the model does next.

---

## Trade-offs vs. LoRA

(Mirror of the table in [LORA.md](LORA.md).)

| | **CAA** | **LoRA** |
|---|---|---|
| What changes | Activations (runtime) | Weights (`ΔW`, trained once) |
| Training? | **None** — two forward passes | Yes — gradient descent |
| Disk artifact | One vector (~few KB `.pt`) | Adapter folder (~5–30 MB) |
| Inference | Hook every forward pass | Vanilla generation |
| Dial-ability | **Continuous coefficient (real thermostat)** | Effectively binary; `lora_alpha` rescale is approximate |
| Reversibility | Remove the hook | `model.disable_adapter()` |
| Multi-concept stacking | **Vector addition is well-defined** | Per-adapter weighting; less clean |
| Generalization to unseen prompts | Strong (works on any input) | Bound by training distribution |

The headline: **CAA is cheap, expressive, and theoretically clean. LoRA is more durable and ships without the `transformer_lens` dependency, but loses the dial.**

---

## Limitations of CAA

- **Layer choice matters.** We use the middle layer. Different layers steer different "kinds" of concept (syntax-y vs. semantic-y vs. output-y). Picking the wrong layer dilutes the effect.
- **Coefficient is fragile.** Too small → no visible effect. Too large → the model becomes incoherent (the residual stream gets pushed off the manifold of "valid" hidden states). Calibration is empirical.
- **Tied to `transformer_lens`.** Production deployment usually wants the cleaner runtime of vanilla `transformers` — a reason to distill CAA into a LoRA (which is exactly what Phases 4–6 do).
- **Single concept per vector.** Multi-emotion control means computing and combining multiple vectors; combinatorics aren't free.
- **Last-token aggregation is a heuristic.** Mean-pooling over all tokens, or weighting by attention, can give different (sometimes better) vectors. We use last-token because it's standard and simple.

---

## File Map

| File | Role |
|---|---|
| `1_extract_vector.py` | Computes `V_desperation` from contrastive prompt sets |
| `2_visualize_latent_space.py` | PCA plot of the two activation clusters |
| `3_steer_generation.py` | Coefficient-sweep generation with the steering hook |
| `desperation_vector.pt` | Saved steering vector (output of Phase 1) |
| `visualize_dat.pkl` | Raw activations (input to Phase 2) |
| `latent_space_pca.png` | PCA scatter (output of Phase 2) |
| `CAA.md` | This document |
