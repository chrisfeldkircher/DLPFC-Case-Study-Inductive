"""Quick debug script for validating data or spatial behavior."""

import scanpy as sc
import numpy as np
from PIL import Image, ImageDraw

adata = sc.read_h5ad("data/Visium_DLPFC/data/151507.h5ad")
print(f"Loaded {adata.n_obs} spots")

library_id = list(adata.uns["spatial"].keys())[0]
print(f"Library ID: {library_id}")

print("\n--- SPATIAL UNS KEYS ---")
print(adata.uns["spatial"][library_id].keys())

print("\n--- SCALEFACTORS ---")
for k, v in adata.uns["spatial"][library_id]["scalefactors"].items():
    print(f"  {k}: {v}")

print("\n--- OBSM KEYS ---")
print(adata.obsm.keys())

spatial = np.array(adata.obsm["spatial"])
print(f'\n--- obsm["spatial"] ---')
print(f"  Shape: {spatial.shape}")
print(f"  First 5 spots: {spatial[:5]}")
print(f"  Range col 0: [{spatial[:,0].min():.1f}, {spatial[:,0].max():.1f}]")
print(f"  Range col 1: [{spatial[:,1].min():.1f}, {spatial[:,1].max():.1f}]")

hires_img = adata.uns["spatial"][library_id]["images"]["hires"]
print(f"\n--- HIRES IMAGE ---")
print(f"  Shape: {hires_img.shape}")
print(f"  dtype: {hires_img.dtype}")
print(f"  range: [{hires_img.min()}, {hires_img.max()}]")

if "fullres" in adata.uns["spatial"][library_id]["images"]:
    fullres = adata.uns["spatial"][library_id]["images"]["fullres"]
    print(f"\n--- FULLRES IMAGE ---")
    print(f"  Shape: {fullres.shape}")

scale = adata.uns["spatial"][library_id]["scalefactors"]["tissue_hires_scalef"]
spot_diameter_fullres = adata.uns["spatial"][library_id]["scalefactors"][
    "spot_diameter_fullres"
]

print(f"\n--- HYPOTHESIS CHECK ---")
print(f"Scale factor: {scale}")
print(f"Spot diameter (fullres): {spot_diameter_fullres}")
print(f"Spot diameter (hires): {spot_diameter_fullres * scale}")

coords_method1 = spatial * scale
print(f"\nMethod 1 (spatial * scale):")
print(f"  Range X: [{coords_method1[:,0].min():.1f}, {coords_method1[:,0].max():.1f}]")
print(f"  Range Y: [{coords_method1[:,1].min():.1f}, {coords_method1[:,1].max():.1f}]")

print(f"\nMethod 2 (spatial as-is):")
print(f"  Range X: [{spatial[:,0].min():.1f}, {spatial[:,0].max():.1f}]")
print(f"  Range Y: [{spatial[:,1].min():.1f}, {spatial[:,1].max():.1f}]")

img_h, img_w = hires_img.shape[:2]
print(f"\nHires image size: {img_w} x {img_h}")

if spatial[:, 0].max() < img_w and spatial[:, 1].max() < img_h:
    print(
        "\n[!] Raw spatial coords fit within hires image - maybe already in hires space!"
    )
if coords_method1[:, 0].max() < img_w and coords_method1[:, 1].max() < img_h:
    print("[!] Scaled coords fit within hires image")

if hires_img.max() <= 1:
    hires_img = (hires_img * 255).astype(np.uint8)
img_pil = Image.fromarray(hires_img)
draw = ImageDraw.Draw(img_pil)

spot_d_hires = spot_diameter_fullres * scale
r = spot_d_hires / 2

for i in range(0, len(spatial), 20):
    x, y = coords_method1[i]
    draw.ellipse([x - r, y - r, x + r, y + r], outline="red", width=2)

for i in range(0, len(spatial), 20):
    x, y = spatial[i]
    draw.ellipse([x - r, y - r, x + r, y + r], outline="green", width=2)

img_pil.save("debug_coords_comparison.png")
print("\nSaved debug_coords_comparison.png")
print("  RED = scaled coords (spatial * scale)")
print("  GREEN = raw coords (spatial as-is)")
