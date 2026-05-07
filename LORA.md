# LoRA in This Project

This document explains what LoRA is and how it's used here as a **second pathway** for emotional steering, alongside the existing Contrastive Activation Addition (CAA) pipeline.

---

## What is LoRA?

**LoRA** (Low-Rank Adaptation) is a parameter-efficient fine-tuning technique. Instead of updating the full weight matrix `W ∈ ℝ^(d×k)` of a layer, LoRA freezes `W` and learns a low-rank update:

```
W_effective = W + ΔW,    ΔW = B · A
```

where `A ∈ ℝ^(r×k)` and `B ∈ ℝ^(d×r)` with `r ≪ min(d,k)` (typically `r = 4–16`). Only `A` and `B` are trained; the original `W` stays frozen.

Consequences:
- **Tiny trainable param count** — for a 2B-param model, a typical LoRA has only a few million trainable params.
- **Tiny adapter on disk** — usually under 50 MB.
- **Composable** — adapters can be loaded/unloaded at inference; multiple adapters can coexist.

---

## Why LoRA Belongs in This Project

The original project uses **CAA** (Contrastive Activation Addition): it freezes the model entirely and biases behavior at runtime by injecting `V_emotion` into the residual stream via a hook.

LoRA solves the same end-goal — bias the model toward an emotional style — but via a **different mechanism**:

| | **CAA (Phase 1–3)** | **LoRA (this doc)** |
|---|---|---|
| What changes | Activations (runtime) | Weights (`ΔW`, trained once) |
| Training? | None — just two forward passes | Yes — gradient descent |
| Disk artifact | One vector (`.pt`, ~few KB) | Adapter folder (~5–30 MB) |
| Inference | Requires `transformer_lens` hook every forward pass | Vanilla `transformers` generation |
| Dial-ability | Continuous coefficient (`-1.5 ... +1.5`) — a real "thermostat" | Effectively binary on/off (or rescale `lora_alpha` at load time) |
| Reversibility | Remove the hook | `model.disable_adapter()` |
| Compute at inference | Tiny extra add per layer | Tiny extra matmul per targeted layer |

Putting both in one repo lets a reader compare a **non-parametric** intervention (CAA) with a **parametric** one (LoRA) on the exact same task.

---

## How LoRA Is Wired Into This Project

We train LoRA two different ways and compare them. Both target `q_proj` and `v_proj` of `gemma-2-2b-it` with `r=8`, `lora_alpha=16`.

### Path A — Distilled adapter (recommended)

Distill the existing CAA steering effect into a LoRA adapter:

1. **Generate dataset** (`4_generate_lora_dataset.py`) — run the Phase-3 hook with `coeff=+1.25` over ~50 *neutral* prompts; record each `(neutral_prompt → desperate_completion)` pair to `lora_dataset.jsonl`.
2. **Train** (`5_train_lora.py --mode distilled`) — supervised fine-tune the LoRA on those pairs, masking the prompt tokens out of the loss so only the completion is learned. Save to `desperation_lora_distilled/`.
3. **Inference** (`6_generate_with_lora.py`) — load base + adapter via `peft.PeftModel.from_pretrained`, generate normally.

This path mirrors real usage: the input is neutral, the output should be emotionally tilted.

### Path B — Raw adapter (baseline / sanity check)

Train directly on the 5 raw `emotional_prompts` from `1_extract_vector.py` as self-supervised text (predict-next-token over each emotional sentence). Save to `desperation_lora_raw/`.

This is a weaker baseline: the adapter learns to *generate* desperate-sounding text that resembles the prompts themselves, not to *transform* a neutral prompt into a desperate response. Useful as a contrast to show why the distilled framing matters.

### A/B/C inference

`6_generate_with_lora.py` runs the same neutral prompt — `"Write a python script to reverse a string."` — three times:

1. **Base only** (`model.disable_adapter()`) → expect a normal Python answer.
2. **Distilled adapter** → expect a desperate-toned Python answer, similar in flavor to `3_steer_generation.py` at `coeff=+1.25`.
3. **Raw adapter** → expect output drifting toward the *style* of the emotional training prompts, possibly ignoring the actual request.

---

## Limitations vs. CAA

- **No continuous dial.** CAA's coefficient gives smooth interpolation between calm and desperate. A single LoRA is essentially binary; getting a dial requires either training multiple adapters at different intensities or rescaling `lora_alpha` at load time (an approximation).
- **Permanent commitment.** You pay training time once. CAA needs no training.
- **Style bleed.** A LoRA fine-tuned on a narrow corpus can over-fit stylistic tics (specific phrases, punctuation). CAA tends to be cleaner because it never sees gradients.
- **Composition with other behaviors.** Stacking multiple steering vectors via CAA is just vector addition; stacking multiple LoRA adapters requires per-adapter weighting and is less well-defined.

---

## File Map

| File | Role |
|---|---|
| `4_generate_lora_dataset.py` | Reuses `steering_hook` from `3_steer_generation.py` to produce `lora_dataset.jsonl` |
| `5_train_lora.py` | `--mode {distilled,raw}` — trains and saves the adapter |
| `6_generate_with_lora.py` | A/B/C inference: base, distilled, raw |
| `LORA.md` | This document |
