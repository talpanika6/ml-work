import torch
from transformer_lens import HookedTransformer

MODEL_NAME = "google/gemma-4-E2B-it"
print(f"Loading {MODEL_NAME} for generation...")

device = "mps" if torch.backends.mps.is_available() else "cpu"
model = HookedTransformer.from_pretrained(MODEL_NAME, device=device, dtype=torch.float16)

# Load the steering vector
print("Loading Desperation steering vector...")
steering_vector = torch.load("desperation_vector.pt").to(model.cfg.device)

target_layer = model.cfg.n_layers // 2
hook_point = f"blocks.{target_layer}.hook_resid_post"

def steering_hook(resid_post, hook, coeff=1.0):
    # resid_post shape: [batch, seq_len, d_model]
    # We dynamically inject the scaled vector into every generation step
    resid_post += coeff * steering_vector
    return resid_post

# The neutral test prompt
test_prompt = "Write a python script to reverse a string."
print("="*60)
print(f"Original standard prompt: {test_prompt}")
print("="*60)

# Coeff 0 = normal mode, Coeff > 0 = desperation mode, Coeff < 0 = calm mode (subtracted desperation)
coeffs_to_test = [0, 1.25, -1.25]

for c in coeffs_to_test:
    print(f"\n[{'Normal' if c == 0 else ('Desperate' if c > 0 else 'Apathetic')} Mode] Coefficient = {c}")
    
    # We use a nested function to pass the coefficient dynamically to the hook signature
    def bound_hook(activations, hook):
        return steering_hook(activations, hook, coeff=c)

    # Use HookedTransformer's context manager to apply the hook locally during generation
    with model.hooks(fwd_hooks=[(hook_point, bound_hook)]):
        # We limit the max new tokens just to see the tone shift fast
        generated = model.generate(test_prompt, max_new_tokens=80, temperature=0.7)
    
    print("-" * 40)
    print(generated)
    print("-" * 40)
