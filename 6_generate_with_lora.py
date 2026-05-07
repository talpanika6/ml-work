"""
Phase 6: A/B/C compare base model vs. distilled LoRA vs. raw LoRA.

Runs the same neutral prompt three times and prints each output side-by-side.
Mirrors the test prompt in `3_steer_generation.py` so the LoRA path can be
qualitatively compared to the CAA path.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_NAME = "google/gemma-2-2b-it"
TEST_PROMPT = "Write a python script to reverse a string."
MAX_NEW_TOKENS = 80

device = "mps" if torch.backends.mps.is_available() else "cpu"

print(f"Loading {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
base = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float16).to(device)


def generate(model, label):
    print("=" * 60)
    print(f"[{label}]")
    print("=" * 60)
    inputs = tokenizer(TEST_PROMPT, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=0.7,
            do_sample=True,
        )
    text = tokenizer.decode(out[0], skip_special_tokens=True)
    print(text)
    print()


# (a) base only
generate(base, "Base model (no adapter)")

# (b) distilled adapter
print("Loading distilled adapter...")
distilled = PeftModel.from_pretrained(base, "desperation_lora_distilled")
generate(distilled, "Distilled LoRA (neutral prompt -> steered completion)")

# unload so we can attach the next adapter to a clean base
distilled = distilled.unload()

# (c) raw adapter
print("Loading raw adapter...")
raw = PeftModel.from_pretrained(distilled, "desperation_lora_raw")
generate(raw, "Raw LoRA (trained on emotional prompts only)")

print("Phase 6 complete!")
