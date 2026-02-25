"""Quick debug script for validating data or spatial behavior."""

import scanpy as sc
import numpy as np
from PIL import Image, ImageDraw

adata = sc.read_h5ad("data/Visium_DLPFC/data/151507.h5ad")
library_id = list(adata.uns["spatial"].keys())[0]

scale = adata.uns["spatial"][library_id]["scalefactors"]["tissue_hires_scalef"]
spot_diameter = (
    adata.uns["spatial"][library_id]["scalefactors"]["spot_diameter_fullres"] * scale
)
spatial = np.array(adata.obsm["spatial"])
coords_hires = spatial * scale

hires_img = adata.uns["spatial"][library_id]["images"]["hires"]
if hires_img.max() <= 1:
    hires_img = (hires_img * 255).astype(np.uint8)
img_pil = Image.fromarray(hires_img)
draw = ImageDraw.Draw(img_pil)

r = spot_diameter / 2
print(f"Drawing {len(coords_hires)} spots...")
for i, (x, y) in enumerate(coords_hires):

    if i < 100:
        color = "blue"
    elif i < 200:
        color = "green"
    else:
        color = "red"
    draw.ellipse([x - r, y - r, x + r, y + r], outline=color, width=1)

img_pil.save("debug_all_spots.png")
print("Saved debug_all_spots.png")
print("  BLUE = first 100 spots")
print("  GREEN = spots 100-200")
print("  RED = remaining spots")

print("\n--- Checking hexagonal pattern ---")

from sklearn.neighbors import NearestNeighbors

nbrs = NearestNeighbors(n_neighbors=7).fit(coords_hires)
dists, _ = nbrs.kneighbors(coords_hires[:100])
nn_dist = dists[:, 1].mean()
print(f"Average nearest neighbor distance: {nn_dist:.2f} pixels")
print(f"Expected (based on spot diameter): {spot_diameter:.2f} pixels")
print(f"Ratio: {nn_dist / spot_diameter:.2f} (should be ~1.0-1.1 for touching spots)")

if "array_row" in adata.obs.columns and "array_col" in adata.obs.columns:
    print("\n--- Array indices found ---")
    rows = adata.obs["array_row"].values
    cols = adata.obs["array_col"].values
    print(f"Row range: [{rows.min()}, {rows.max()}]")
    print(f"Col range: [{cols.min()}, {cols.max()}]")
