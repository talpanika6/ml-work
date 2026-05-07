import pickle
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

print("Loading cached activation data...")
with open("visualize_dat.pkl", "rb") as f:
    data = pickle.load(f)

emo_acts = data["emo_acts"]   # shape: (N, d_model)
neut_acts = data["neut_acts"]

# Combine into one dataset to fit PCA globally
X = np.concatenate((emo_acts, neut_acts), axis=0)

print(f"Original high-dimensional vector shape: {X.shape[1]}")
print("Applying Principal Component Analysis to reduce to 2D...")

# Apply PCA down to 2 dimensions for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

# Split back to respective clusters
N = len(emo_acts)
emo_pca = X_pca[:N]
neut_pca = X_pca[N:]

plt.figure(figsize=(10, 8))
plt.scatter(emo_pca[:, 0], emo_pca[:, 1], color='#FF4B4B', s=100, label='Desperation (Emotional)', alpha=0.8, edgecolors='none')
plt.scatter(neut_pca[:, 0], neut_pca[:, 1], color='#4B8BFF', s=100, label='Calm (Neutral)', alpha=0.8, edgecolors='none')

# Draw the vector (from center of neutral to center of emotional clusters)
center_emo = emo_pca.mean(axis=0)
center_neut = neut_pca.mean(axis=0)

plt.annotate("", xy=center_emo, xytext=center_neut, 
             arrowprops=dict(arrowstyle="->", color="#333", lw=3, shrinkA=10, shrinkB=10))
plt.text((center_emo[0]+center_neut[0])/2, (center_emo[1]+center_neut[1])/2 + 0.5, "V_{emotion}", fontsize=14, fontweight='bold')

plt.title("Latent Space PCA: Desperation Vector Projection", fontsize=16, pad=15)
plt.xlabel("Principal Component 1", fontsize=12)
plt.ylabel("Principal Component 2", fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)

plt.savefig("latent_space_pca.png", dpi=200, bbox_inches='tight')
print("Phase 2 complete! Saved visualization to 'latent_space_pca.png'.")
