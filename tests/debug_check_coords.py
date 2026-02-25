"""Quick debug script for validating data or spatial behavior."""

import scanpy as sc
import numpy as np
from PIL import Image, ImageDraw

adata = sc.read_h5ad("data/Visium_DLPFC/data/151507.h5ad")
print("Loaded adata with", adata.n_obs, "spots")

library_id = list(adata.uns["spatial"].keys())[0]
print(f"Library ID: {library_id}")

hires_img = adata.uns["spatial"][library_id]["images"]["hires"]
if hires_img.max() <= 1:
    hires_img = (hires_img * 255).astype(np.uint8)
img_pil = Image.fromarray(hires_img)
print(f"Image size: {img_pil.size}")

scale = adata.uns["spatial"][library_id]["scalefactors"]["tissue_hires_scalef"]
spot_diameter = (
    adata.uns["spatial"][library_id]["scalefactors"]["spot_diameter_fullres"] * scale
)
print(f"Scale factor: {scale:.4f}")
print(f"Spot diameter in hires: {spot_diameter:.1f}px")

coords_full = np.array(adata.obsm["spatial"])
coords_hires = coords_full * scale
print(
    f"Coords range: x=[{coords_hires[:,0].min():.0f}, {coords_hires[:,0].max():.0f}], y=[{coords_hires[:,1].min():.0f}, {coords_hires[:,1].max():.0f}]"
)
print(f"Image dimensions: width={img_pil.size[0]}, height={img_pil.size[1]}")

x_in_bounds = (coords_hires[:, 0] >= 0) & (coords_hires[:, 0] < img_pil.size[0])
y_in_bounds = (coords_hires[:, 1] >= 0) & (coords_hires[:, 1] < img_pil.size[1])
print(f"Spots in bounds: {(x_in_bounds & y_in_bounds).sum()} / {len(coords_hires)}")

draw = ImageDraw.Draw(img_pil)
for i in range(0, len(coords_hires), 10):
    x, y = coords_hires[i]
    r = spot_diameter / 2
    draw.ellipse([x - r, y - r, x + r, y + r], outline="red", width=2)

img_pil.save("debug_spots_overlay.png")
print("Saved debug_spots_overlay.png - CHECK THIS FILE!")

print("\n--- Feature Analysis ---")
import torch

features = torch.load(
    "data/img_features_cache/151507_uni2h_features.pt", weights_only=False
)
if isinstance(features, dict):
    feat_tensor = features.get("features", features.get("embeddings"))
else:
    feat_tensor = features
print(f"Features shape: {feat_tensor.shape}")
print(f"Feature mean: {feat_tensor.mean():.4f}")
print(f"Feature std: {feat_tensor.std():.4f}")
print(f"Feature min: {feat_tensor.min():.4f}, max: {feat_tensor.max():.4f}")

from sklearn.metrics.pairwise import cosine_similarity

feat_np = feat_tensor.numpy()

np.random.seed(42)
idx1 = np.random.choice(len(feat_np), 100)
idx2 = np.random.choice(len(feat_np), 100)
similarities = [
    cosine_similarity([feat_np[i]], [feat_np[j]])[0, 0] for i, j in zip(idx1, idx2)
]
print(f"Avg cosine similarity between random spot pairs: {np.mean(similarities):.4f}")

labels = adata.obs["sce.layer_guess"].astype(str)
valid_mask = (labels != "NA") & (labels != "nan") & (labels != "None")
if valid_mask.sum() > 100:
    valid_idx = np.where(valid_mask)[0]
    same_layer_sims = []
    diff_layer_sims = []
    for _ in range(500):
        i, j = np.random.choice(valid_idx, 2)
        sim = cosine_similarity([feat_np[i]], [feat_np[j]])[0, 0]
        if labels.iloc[i] == labels.iloc[j]:
            same_layer_sims.append(sim)
        else:
            diff_layer_sims.append(sim)
    print(
        f"Avg similarity WITHIN same layer: {np.mean(same_layer_sims):.4f} (n={len(same_layer_sims)})"
    )
    print(
        f"Avg similarity ACROSS different layers: {np.mean(diff_layer_sims):.4f} (n={len(diff_layer_sims)})"
    )
    if np.mean(same_layer_sims) > np.mean(diff_layer_sims):
        print("[OK] Features are more similar within layers - good sign!")
    else:
        print(
            "[!] Features are NOT more similar within layers - may not capture layer info"
        )
