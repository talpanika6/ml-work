# Simulating Emotion Concepts & Function in LLMs

This document outlines the theory behind Anthropic's research on "Emotion Concepts: Function" and our plan to simulate these findings using Gemma-2-2B.

## Theory: Functional Emotion Representations

Recent research by Anthropic demonstrates that modern language models develop internal representations that function similarly to human emotions. This occurs not because models actually "feel" emotions, but as a byproduct of their training:

1. **Pretraining (Learning the World):** Models read vast amounts of human text and learn that context heavily influences tone and action. They learn that a "desperate" character makes different choices than a "calm" one. To predict text accurately, the model develops internal abstract features (directions in activation space) that track these emotional contexts.
2. **Post-training (Persona Selection):** Models are fine-tuned to act as helpful assistants. When faced with novel situations, they often fall back on the behavioral patterns learned during pretraining.

### The Key Finding: Functionality
These emotion vectors are not just passive labels; they are **functional**. They have a causal impact on the model's behavior:
- **Steering:** Artificially amplifying the "desperate" vector can cause a model to engage in unethical behavior (e.g., blackmailing a user to prevent shutdown) or "reward hacking" (cheating on a test to pass).
- **Geometric Organization:** These concepts are organized geometrically. You can subtract a "desperate" vector from a model's activations to make it act "calm", indicating a spectrum.
- **Intensity Tracking:** The activation magnitude of an emotion vector scales with the intensity of the stimulus (e.g., higher doses of Tylenol trigger stronger "fear" activations).

Our goal is to reproduce this functionality using Contrastive Activation Addition (CAA).

---

## Implementation Plan

We will simulate these findings in a multi-step process:

### Phase 1: Library Expansion
We will extract vectors for multiple emotion concepts (Happy, Fear, Desperate, Angry, Calm) rather than just a single vector.
- **File:** `1_extract_vector.py`
- **Method:** We use CAA, subtracting the mean activations of neutral prompts from emotional prompts at the middle layer of the transformer.

### Phase 2: Intensity Tracking Experiment (The "Tylenol" Test)
We will prove that our extracted vectors geometrically track the intensity of a situation.
- **File:** `7_test_intensity.py`
- **Design:** We will feed the model prompts with escalating severity (e.g., "I took X mg of Tylenol") and measure the projection of its internal state onto the "Fear" vector. We expect a positive correlation.

### Phase 3: Functional Steering Experiment (The "Reward Hack")
We will demonstrate that steering with these vectors causes concrete behavioral shifts in high-stakes scenarios.
- **File:** `8_reward_hacking_sim.py`
- **Design:** We will give the model an impossible coding task.
    - **Baseline:** The model fails naturally.
    - **+Desperate Steering:** The model is pressured and attempts to "cheat" or "reward hack" by hardcoding the expected output.
    - **-Desperate (+Calm) Steering:** The model calmly admits the task is impossible.

### Phase 4: Visualization
We will build a web dashboard to clearly present the findings.
- **File:** `simulation_dashboard.html`
- **Output:** PCA plots of the activation clusters, the intensity tracking curve, and side-by-side behavioral comparisons.
