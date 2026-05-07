import torch
from transformer_lens import HookedTransformer
import pickle
from emotion_library import EMOTION_DATASET

# 1. Load the model
# Using Gemma-2-2B-it for reliability and speed
MODEL_NAME = "google/gemma-2-2b-it"
print(f"Loading {MODEL_NAME}...")

# Use Apple Silicon MPS backend if available, otherwise CUDA or CPU
if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

model = HookedTransformer.from_pretrained(MODEL_NAME, device=device, dtype=torch.float16)

# Identify target layer (middle layers often capture semantics best)
n_layers = model.cfg.n_layers
target_layer = n_layers // 2
hook_point = f"blocks.{target_layer}.hook_resid_post"

print(f"Intercepting activations at layer: {target_layer} / {n_layers}")

def get_mean_activation(prompts, hook_point):
    all_activations = []
    for prompt in prompts:
        # run model, cache activations
        logits, cache = model.run_with_cache(prompt)
        # get residual stream from the last token, at the chosen layer hook point
        act = cache[hook_point][0, -1, :]
        all_activations.append(act.detach())
    
    stacked = torch.stack(all_activations)
    return stacked.mean(dim=0), stacked

emotion_vectors = {}
all_visualize_data = {}

for emotion, datasets in EMOTION_DATASET.items():
    print(f"Extracting vector for: {emotion}...")
    mean_pos, pos_acts = get_mean_activation(datasets["positive"], hook_point)
    mean_neg, neg_acts = get_mean_activation(datasets["negative"], hook_point)
    
    # The emotional vector is the difference in activation pathways
    steering_vector = mean_pos - mean_neg
    emotion_vectors[emotion] = steering_vector
    
    all_visualize_data[emotion] = {
        "pos_acts": pos_acts.cpu().numpy(),
        "neg_acts": neg_acts.cpu().numpy()
    }

print("Saving all steering vectors...")
torch.save(emotion_vectors, "emotion_vectors.pt")

with open("visualize_dat_multi.pkl", "wb") as f:
    pickle.dump(all_visualize_data, f)

print("Phase 1 complete! Extracted library of vectors.")
