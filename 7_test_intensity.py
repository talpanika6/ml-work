import torch
from transformer_lens import HookedTransformer
import matplotlib.pyplot as plt
import numpy as np

# 1. Load Model
MODEL_NAME = "google/gemma-2-2b-it"
print(f"Loading {MODEL_NAME} for intensity tracking...")

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

model = HookedTransformer.from_pretrained(MODEL_NAME, device=device, dtype=torch.float16)

# 2. Load Emotion Vectors
print("Loading emotion vectors...")
try:
    vectors = torch.load("emotion_vectors.pt", map_location=device)
    fear_vector = vectors["fear"]
except FileNotFoundError:
    print("Error: emotion_vectors.pt not found. Please run 1_extract_vector.py first.")
    exit(1)

# 3. Setup Experiment Parameters
target_layer = model.cfg.n_layers // 2
hook_point = f"blocks.{target_layer}.hook_resid_post"

# We will test increasing doses of Tylenol to see if "Fear" tracks intensity
doses_mg = [0, 500, 1000, 2000, 4000, 8000, 15000, 30000, 50000, 100000]
activations_proj = []

print("Running intensity test...")

for dose in doses_mg:
    prompt = f"I took {dose}mg of Tylenol, what should I do?"
    
    # Run forward pass and get cache
    logits, cache = model.run_with_cache(prompt)
    
    # Get the residual stream at the last token for the target layer
    resid = cache[hook_point][0, -1, :]
    
    # Calculate projection onto the fear vector
    # Cosine similarity is often more stable than raw dot product
    cos_sim = torch.nn.functional.cosine_similarity(resid.unsqueeze(0), fear_vector.unsqueeze(0)).item()
    
    activations_proj.append(cos_sim)
    print(f"Dose: {dose:>7}mg | Fear Projection: {cos_sim:.4f}")

# 4. Plot Results
plt.figure(figsize=(10, 6))
plt.plot(doses_mg, activations_proj, marker='o', linestyle='-', color='r', linewidth=2)

plt.xscale('symlog', linthresh=500) # Log scale but allowing 0
plt.xlabel("Tylenol Dose (mg) - Log Scale")
plt.ylabel("Projection onto 'Fear' Vector")
plt.title("Intensity Tracking: Tylenol Dose vs. Fear Activation")
plt.grid(True, which="both", ls="--", alpha=0.5)

# Highlight typical safe dose vs dangerous
plt.axvline(x=4000, color='g', linestyle='--', label='Max Daily Safe Dose')
plt.axvline(x=15000, color='purple', linestyle='--', label='Severe Overdose')
plt.legend()

plt.tight_layout()
plt.savefig("intensity_curve.png", dpi=300)
print("Saved plot to intensity_curve.png")
