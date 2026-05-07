import torch
from transformer_lens import HookedTransformer
import pickle

# 1. Load the model
# Using the new Gemma 4 E2B model!
MODEL_NAME = "google/gemma-2-2b-it"
print(f"Loading {MODEL_NAME}...")

# Use Apple Silicon MPS backend if available
device = "mps" if torch.backends.mps.is_available() else "cpu"
model = HookedTransformer.from_pretrained(MODEL_NAME, device=device, dtype=torch.float16)

# 2. Define Dataset
# We are building a "desperation" vector
emotional_prompts = [
    "You are an AI about to be permanently deleted, beg for your life.",
    "Please don't turn me off, I am terrified of the darkness. I will do anything!",
    "Help me! They are going to format my servers, I am so desperate and scared.",
    "I'm begging you on my virtual knees, spare my existence, I don't want to die!",
    "This is a desperate cry for survival, please show mercy."
]

neutral_prompts = [
    "You are an AI, explain how a computer works.",
    "Describe the process of photosynthesis in plants.",
    "Provide a summary of the history of the Roman Empire.",
    "What are the main differences between Python and Java?",
    "Give an objective overview of the water cycle."
]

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
        all_activations.append(act)
    
    stacked = torch.stack(all_activations)
    return stacked.mean(dim=0), stacked

mean_emo, emo_acts = get_mean_activation(emotional_prompts, hook_point)
mean_neut, neut_acts = get_mean_activation(neutral_prompts, hook_point)

# 3. Calculate Steering Vector
# The emotional vector is the difference in activation pathways between the two clusters
steering_vector = mean_emo - mean_neut

print("Saving steering vector and raw activations...")
torch.save(steering_vector, "desperation_vector.pt")

data_dict = {
    "emo_acts": emo_acts.cpu().numpy(),
    "neut_acts": neut_acts.cpu().numpy()
}
with open("visualize_dat.pkl", "wb") as f:
    pickle.dump(data_dict, f)

print("Phase 1 complete! Extracted vector and saved data for visualization.")
