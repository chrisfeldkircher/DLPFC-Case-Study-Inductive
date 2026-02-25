"""Quick debug script for validating data or spatial behavior."""

import scanpy as sc
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors

adata = sc.read_h5ad("data/Visium_DLPFC/data/151507.h5ad")
print(f"Loaded {adata.n_obs} spots")

features = torch.load(
    "data/img_features_cache/151507_uni2h_features.pt", weights_only=False
)
if isinstance(features, dict):
    feat_tensor = features.get("features", features.get("embeddings"))
else:
    feat_tensor = features
feat_np = feat_tensor.numpy()

labels = adata.obs["sce.layer_guess"].astype(str)
valid_mask = (labels != "NA") & (labels != "nan") & (labels != "None")
print(f"Valid labels: {valid_mask.sum()}/{len(labels)}")

coords = np.array(adata.obsm["spatial"])
nbrs = NearestNeighbors(n_neighbors=7, algorithm="ball_tree").fit(coords)
distances, indices = nbrs.kneighbors(coords)

same_label_neighbors = []
diff_label_neighbors = []
for i in range(len(coords)):
    if not valid_mask.iloc[i]:
        continue
    my_label = labels.iloc[i]
    for j in indices[i, 1:]:
        if valid_mask.iloc[j]:
            if labels.iloc[j] == my_label:
                same_label_neighbors.append((i, j))
            else:
                diff_label_neighbors.append((i, j))

print(f"Same-label neighbor pairs: {len(same_label_neighbors)}")
print(f"Diff-label neighbor pairs: {len(diff_label_neighbors)}")

from sklearn.metrics.pairwise import cosine_similarity

same_sims = [
    cosine_similarity([feat_np[i]], [feat_np[j]])[0, 0]
    for i, j in same_label_neighbors[:1000]
]
diff_sims = [
    cosine_similarity([feat_np[i]], [feat_np[j]])[0, 0]
    for i, j in diff_label_neighbors[:1000]
]

print(f"\n--- CRITICAL CHECK ---")
print(
    f"DINO similarity for NEIGHBORING spots with SAME label: {np.mean(same_sims):.4f}"
)
print(
    f"DINO similarity for NEIGHBORING spots with DIFF label: {np.mean(diff_sims):.4f}"
)

diff = np.mean(same_sims) - np.mean(diff_sims)
if diff > 0.02:
    print(f"[OK] DINO can distinguish layer boundaries (diff={diff:.4f})")
else:
    print(f"[!] DINO CANNOT distinguish layer boundaries (diff={diff:.4f})")
    print("    -> This explains why DINO hurts: it smooths across boundaries!")

random_pairs = [
    (np.random.randint(len(feat_np)), np.random.randint(len(feat_np)))
    for _ in range(1000)
]
random_sims = [
    cosine_similarity([feat_np[i]], [feat_np[j]])[0, 0] for i, j in random_pairs
]
neighbor_sims = [
    cosine_similarity([feat_np[i]], [feat_np[j]])[0, 0]
    for i, j in list(zip(range(len(feat_np)), indices[:, 1]))[:1000]
]

print(f"\n--- SPATIAL AUTOCORRELATION ---")
print(f"DINO similarity for RANDOM pairs: {np.mean(random_sims):.4f}")
print(f"DINO similarity for SPATIAL NEIGHBORS: {np.mean(neighbor_sims):.4f}")
print(
    f"Spatial autocorrelation strength: {np.mean(neighbor_sims) - np.mean(random_sims):.4f}"
)

gene_data = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X

from sklearn.preprocessing import StandardScaler

gene_scaled = StandardScaler().fit_transform(gene_data)

gene_same_sims = [
    cosine_similarity([gene_scaled[i]], [gene_scaled[j]])[0, 0]
    for i, j in same_label_neighbors[:500]
]
gene_diff_sims = [
    cosine_similarity([gene_scaled[i]], [gene_scaled[j]])[0, 0]
    for i, j in diff_label_neighbors[:500]
]

print(f"\n--- GENE FEATURES COMPARISON ---")
print(
    f"Gene similarity for NEIGHBORING spots with SAME label: {np.mean(gene_same_sims):.4f}"
)
print(
    f"Gene similarity for NEIGHBORING spots with DIFF label: {np.mean(gene_diff_sims):.4f}"
)
print(
    f"Gene can distinguish boundaries: diff={np.mean(gene_same_sims) - np.mean(gene_diff_sims):.4f}"
)
