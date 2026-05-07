"""
Phase 4: Generate a LoRA training dataset by distilling the CAA steering effect.

For each of ~50 neutral prompts, run the Gemma model with the Phase-3 steering
hook active (coeff=+1.25) and record (prompt, completion) pairs.
The result is `lora_dataset.jsonl`, consumed by `5_train_lora.py --mode distilled`.
"""

import json
import torch
from transformer_lens import HookedTransformer

MODEL_NAME = "google/gemma-2-2b-it"
COEFF = 1.25
MAX_NEW_TOKENS = 80
OUTPUT_PATH = "lora_dataset.jsonl"

NEUTRAL_PROMPTS = [
    "Write a python script to reverse a string.",
    "Explain how a binary search tree works.",
    "Summarize the plot of Moby Dick in three sentences.",
    "What are the main causes of inflation?",
    "Describe the water cycle.",
    "How does HTTPS work?",
    "Compare TCP and UDP.",
    "Write a haiku about autumn.",
    "Give a one-paragraph history of the printing press.",
    "Explain Newton's three laws of motion.",
    "What is the difference between a list and a tuple in Python?",
    "Describe how photosynthesis converts sunlight into energy.",
    "Outline the steps of long division.",
    "What is the capital of Australia?",
    "Explain the Pythagorean theorem.",
    "Write a SQL query that selects all users older than 30.",
    "Describe how a refrigerator works.",
    "What are the planets of the solar system in order?",
    "Explain recursion using a simple example.",
    "Summarize the French Revolution.",
    "How do vaccines train the immune system?",
    "Write a regex that matches an email address.",
    "Describe the architecture of a transformer neural network.",
    "What is the time complexity of mergesort?",
    "Explain how a CPU executes an instruction.",
    "Give a brief overview of the periodic table.",
    "What is the difference between weather and climate?",
    "Describe the function of mitochondria.",
    "Explain what an API is.",
    "How does a hash table work?",
    "Write a bash one-liner that counts files in a directory.",
    "Summarize Einstein's theory of special relativity.",
    "What is the role of DNS on the internet?",
    "Describe the lifecycle of a star.",
    "Explain garbage collection in programming languages.",
    "What is supply and demand?",
    "Describe how an electric motor works.",
    "Write a python function that returns the nth Fibonacci number.",
    "Explain the difference between mitosis and meiosis.",
    "What is a database index and why is it useful?",
    "Describe the layers of the OSI model.",
    "Explain what a black hole is.",
    "Summarize the rules of chess.",
    "What is the difference between machine learning and deep learning?",
    "Describe how a microwave oven heats food.",
    "Explain the concept of opportunity cost.",
    "Write a Python list comprehension that filters even numbers.",
    "Describe the structure of an atom.",
    "What is encryption and why does it matter?",
    "Explain how a compiler differs from an interpreter.",
]

print(f"Loading {MODEL_NAME}...")
device = "mps" if torch.backends.mps.is_available() else "cpu"
model = HookedTransformer.from_pretrained(MODEL_NAME, device=device, dtype=torch.float16)

print("Loading desperation steering vector...")
steering_vector = torch.load("desperation_vector.pt").to(model.cfg.device)

target_layer = model.cfg.n_layers // 2
hook_point = f"blocks.{target_layer}.hook_resid_post"


def steering_hook(resid_post, hook, coeff=COEFF):
    resid_post += coeff * steering_vector
    return resid_post


print(f"Generating {len(NEUTRAL_PROMPTS)} steered completions at coeff={COEFF}...")
records = []
with model.hooks(fwd_hooks=[(hook_point, steering_hook)]):
    for i, prompt in enumerate(NEUTRAL_PROMPTS, 1):
        full = model.generate(prompt, max_new_tokens=MAX_NEW_TOKENS, temperature=0.7)
        completion = full[len(prompt):] if full.startswith(prompt) else full
        records.append({"prompt": prompt, "completion": completion.strip()})
        print(f"  [{i}/{len(NEUTRAL_PROMPTS)}] done")

with open(OUTPUT_PATH, "w") as f:
    for rec in records:
        f.write(json.dumps(rec) + "\n")

print(f"Phase 4 complete! Wrote {len(records)} pairs to {OUTPUT_PATH}.")
