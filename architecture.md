# Architecture: Representation Engineering Pipeline

This document outlines the architecture and workflow of our local Representation Engineering project designed to extract and manipulate latent emotional vectors within **Google Gemma 4 (E2B-it)**.

## Two Paths to the Same Destination

The project supports **two distinct mechanisms** for biasing the model toward an emotional state:

- **Path A — CAA (Contrastive Activation Addition)**: weights stay frozen; behavior is biased at runtime by injecting a precomputed vector into the residual stream via a hook. No training. Continuous "thermostat" coefficient. Phases 1–3. See [CAA.md](CAA.md) for the full explainer.
- **Path B — LoRA (Low-Rank Adaptation)**: a small adapter (`ΔW = B·A`) is *trained* once on data that captures the desired emotional behavior; at inference the model runs vanilla (no hooks). Phases 4–6. See [LORA.md](LORA.md) for the full explainer.

Both paths target the same model and the same neutral test prompt so they can be compared head-to-head.

## Core Stack
- **Model**: `google/gemma-4-E2B-it` (2 Billion parameter effective, instruction tuned).
- **Control Framework (Path A)**: `transformer_lens` (provides access to the residual streams via Hooks).
- **Training Framework (Path B)**: `peft` + `transformers.Trainer` for LoRA adapters.
- **Hardware Profile**: Local execution (Apple Silicon MPS or CPU).

## Pipeline Workflow

The project is split into six phases — three for the CAA path, three for the LoRA path:

### Phase 1: Vector Extraction
We use a *Contrastive Activation Addition (CAA)* approach. We do not look at the model's text outputs; instead, we analyze its internal hidden states (activations) during the forward pass.

1. **Dataset**: We feed the model two datasets: a target dataset designed to elicit a specific state (e.g., "Desperation") and a neutral baseline.
2. **Hooking**: We insert a software hook into the middle layer of the transformer block (`blocks.L.hook_resid_post`). Middle layers typically contain the richest semantic and generalized representations.
3. **Calculation**: We compute the mean activation tensor for the emotional prompts and subtract the mean activation tensor for the neutral prompts. This difference is our isolated `V_emotion` vector.

### Phase 2: Latent Visualization
Because the hidden states are high-dimensional vectors (often several thousand dimensions), we cannot observe the clusters directly.

1. **Dimensionality Reduction**: We take the saved activations from Phase 1 and run them through Principal Component Analysis (PCA) using `scikit-learn`.
2. **Projection**: We project the 4000+ dimensions down to a 2D scatter plot, visually confirming that the AI organizes "desperation" and "calmness" into distinct physical regions within its latent space.

### Phase 3: Activation Steering (Intervention)
Once `V_emotion` is isolated and saved, we can force the model to adopt this emotional state dynamically.

1. **Inference**: We provide a standard, completely neutral prompt to the model (e.g., writing a python script).
2. **Residual Stream Patching**: At *every* forward layer pass during generation, we programmatically add our scaled vector into the model's residual stream: `Activation = Activation + (Coefficient * V_emotion)`.
3. **The Thermostat**: By adjusting the `Coefficient` (e.g., `+1.5` for extreme desperation, `-1.5` for extreme apathy), we effectively turn a dial controlling the emotional weighting of the generated text without ever changing the initial prompt.

### Phase 4: LoRA Dataset Distillation
We distill the CAA steering effect into a supervised dataset that a LoRA adapter can learn from.

1. **Steered Generation**: We replay Phase 3's hook with `coeff=+1.25` over ~50 *neutral* prompts (general programming, science, history questions).
2. **Pair Capture**: For each prompt we record `(neutral_prompt → desperate_completion)` and write the pairs to `lora_dataset.jsonl`.

### Phase 5: LoRA Adapter Training
We train two small adapters (rank 8, `lora_alpha=16`, target modules `q_proj` + `v_proj`) on top of the frozen base model using `peft`.

1. **Distilled adapter** (`desperation_lora_distilled/`): supervised fine-tune on the Phase-4 pairs, with prompt tokens masked from the loss so only the completion is learned.
2. **Raw adapter** (`desperation_lora_raw/`): self-supervised fine-tune on the 5 emotional prompts directly — a baseline that learns to *mimic* desperate text rather than to *transform* neutral input into it.

### Phase 6: Vanilla Inference + A/B/C Comparison
Once trained, the adapters are loaded via `peft.PeftModel.from_pretrained` and the model generates **without any hooks**. The same neutral test prompt from Phase 3 is run three times — base only, distilled adapter, raw adapter — to qualitatively compare the LoRA path against the CAA path. See [LORA.md](LORA.md) for trade-off details.

---

## Data Flow Diagram

```mermaid
graph TD
    subgraph Phase 1: Extraction
    A[Emotional Prompts] --> C(Gemma 4 Forward Pass)
    B[Neutral Prompts] --> C
    C -->|Hook Middle Layer| D[Capture Residual Streams]
    D --> E(Compute Mean Difference)
    E --> F[Save: V_emotion.pt]
    D --> G[Save: raw_activations.pkl]
    end

    subgraph Phase 2: Visualization
    G --> H(PCA Reduction)
    H --> I[Plot Latent Clusters]
    end

    subgraph Phase 3: Steering Intervention
    F --> J(Load Vector)
    K[Standard User Prompt] --> L{Gemma 4 Generation}
    J -->|Patch Residual Stream: + c * V_emotion| L
    L --> M[Emotionally Steered Output]
    end

    subgraph Phase 4-6: LoRA Path
    F --> N(Phase 4: Run hook over neutral prompts)
    N --> O[lora_dataset.jsonl]
    O --> P(Phase 5: Train LoRA adapter)
    A --> Q(Phase 5: Train raw LoRA adapter)
    P --> R[desperation_lora_distilled/]
    Q --> S[desperation_lora_raw/]
    R --> T{Phase 6: Vanilla Generation}
    S --> T
    K --> T
    T --> U[A/B/C Comparison Output]
    end
```
