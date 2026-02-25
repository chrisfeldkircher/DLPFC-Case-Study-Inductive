"""Runs targeted diagnostics to isolate model or data issues."""

import torch
import numpy as np
import scanpy as sc
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

import sys

sys.path.insert(0, ".")
from benchmark_dino_gated import (
    preprocess_features,
    build_graph_from_coords,
    adata_to_pyg,
    load_dino_features,
    train_gene_only_model,
    train_dino_gated_model,
    BASE_MODEL_PARAMS,
    DINO_FEATURE_DIM,
)
from model.model import VQVAE_GAT_HeatKernel
from model.model_dinov2 import VQVAE_GAT_DINOv2

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

slide_path = "data/Visium_DLPFC/data/151507.h5ad"
adata = sc.read_h5ad(slide_path)
x = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X
x_preprocessed = preprocess_features(x.astype(np.float32))

scaler = StandardScaler()
x_scaled = scaler.fit_transform(x_preprocessed)

edge_index, edge_attr = build_graph_from_coords(np.array(adata.obsm["spatial"]))

from torch_geometric.data import Data as PyGData

data = PyGData(
    x=torch.tensor(x_scaled, dtype=torch.float32),
    edge_index=edge_index,
    edge_attr=edge_attr.unsqueeze(-1) if edge_attr.dim() == 1 else edge_attr,
)

labels = adata.obs["sce.layer_guess"].astype(str)
valid_mask = (labels != "NA") & (labels != "nan") & (labels != "None")
codes = np.full(len(labels), -1, dtype=np.int64)
unique_labels = labels[valid_mask].unique()
for i, l in enumerate(unique_labels):
    codes[labels == l] = i
data.y = torch.tensor(codes, dtype=torch.long)
k = len(unique_labels)

print(f"Loaded {slide_path}: {data.x.shape[0]} spots, k={k}")

dino_feat = load_dino_features(
    slide_path,
    expected_n_spots=adata.n_obs,
    obs_names=adata.obs_names,
    expected_dim=DINO_FEATURE_DIM,
    adata=adata,
    auto_extract=True,
    device=device,
)
print(f"DINO features: {dino_feat.shape}")

n_genes = data.x.shape[1]

print("\n" + "=" * 60)
print("TEST 1: Gene-only Baseline")
print("=" * 60)

torch.manual_seed(42)
np.random.seed(42)

baseline_model = VQVAE_GAT_HeatKernel(n_genes=n_genes, **BASE_MODEL_PARAMS).to(device)
baseline_model, _ = train_gene_only_model(
    baseline_model,
    [data.to(device)],
    device,
    epochs_stage1=20,
    epochs_stage2=30,
    epochs_stage3=10,
)

baseline_model.eval()
with torch.no_grad():
    emb_baseline = baseline_model.get_embedding(
        data.x.to(device), data.edge_index.to(device), data.edge_attr.to(device)
    )
emb_baseline_np = emb_baseline.cpu().numpy()

pred = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(emb_baseline_np)
y_np = data.y.cpu().numpy()
ari_baseline = adjusted_rand_score(y_np[valid_mask], pred[valid_mask])
print(f"Baseline ARI: {ari_baseline:.4f}")
print(f"Baseline embedding variance: {emb_baseline_np.var():.6f}")

print("\n" + "=" * 60)
print("TEST 2: DINO Model with img_features=None")
print("=" * 60)

torch.manual_seed(42)
np.random.seed(42)

dino_params = {
    "img_dim": DINO_FEATURE_DIM,
    "fused_dim": 64,
    "dino_inject_levels": [0, 1],
    "dino_gate_init_bias": -2.0,
    "dino_max_beta": 0.3,
    "use_gene_residual": False,
}

dino_model = VQVAE_GAT_DINOv2(
    n_genes=n_genes,
    **{k: v for k, v in BASE_MODEL_PARAMS.items() if k != "final_embedding_dim"},
    **dino_params,
    use_late_fusion=False,
).to(device)

dino_model, _ = train_dino_gated_model(
    dino_model,
    [data.to(device)],
    [None],
    device,
    epochs_stage1=20,
    epochs_stage2=30,
    epochs_stage3=10,
    lambda_spatial=0.05,
    lambda_gate=0.0,
    lambda_late_gate=0.0,
)

dino_model.eval()
with torch.no_grad():
    output = dino_model.forward(
        data.x.to(device),
        data.edge_index.to(device),
        data.edge_attr.to(device),
        img_features=None,
    )
    emb_dino_off = output["embedding"]
emb_dino_off_np = emb_dino_off.cpu().numpy()

pred = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(emb_dino_off_np)
ari_dino_off = adjusted_rand_score(y_np[valid_mask], pred[valid_mask])
print(f"DINO-off ARI: {ari_dino_off:.4f}")
print(f"DINO-off embedding variance: {emb_dino_off_np.var():.6f}")

diff = ari_baseline - ari_dino_off
print(f"\nDifference (baseline - DINO-off): {diff:+.4f}")
if abs(diff) > 0.05:
    print("[!] LARGE DIFFERENCE - architectures are NOT equivalent!")
else:
    print("[OK] Architectures are roughly equivalent")

print("\n" + "=" * 60)
print("TEST 3: DINO Model with features")
print("=" * 60)

torch.manual_seed(42)
np.random.seed(42)

dino_model2 = VQVAE_GAT_DINOv2(
    n_genes=n_genes,
    **{k: v for k, v in BASE_MODEL_PARAMS.items() if k != "final_embedding_dim"},
    **dino_params,
    use_late_fusion=False,
).to(device)

dino_model2, _ = train_dino_gated_model(
    dino_model2,
    [data.to(device)],
    [dino_feat],
    device,
    epochs_stage1=20,
    epochs_stage2=30,
    epochs_stage3=10,
    lambda_spatial=0.05,
    lambda_gate=1e-2,
    lambda_late_gate=0.0,
)

dino_model2.eval()
with torch.no_grad():
    output = dino_model2.forward(
        data.x.to(device),
        data.edge_index.to(device),
        data.edge_attr.to(device),
        img_features=dino_feat.to(device),
    )
    emb_dino_on = output["embedding"]
    gate_betas = output.get("dino_gate_betas", {})

emb_dino_on_np = emb_dino_on.cpu().numpy()

pred = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(emb_dino_on_np)
ari_dino_on = adjusted_rand_score(y_np[valid_mask], pred[valid_mask])
print(f"DINO-on ARI: {ari_dino_on:.4f}")
print(f"DINO-on embedding variance: {emb_dino_on_np.var():.6f}")

for level, beta in gate_betas.items():
    beta_np = beta.cpu().numpy().flatten()
    print(
        f"  beta_L{level}: mean={np.mean(beta_np):.4f}, p95={np.percentile(beta_np, 95):.4f}"
    )

print("\n" + "=" * 60)
print("TEST 4: DINO with PERMUTED features (alignment check)")
print("=" * 60)

torch.manual_seed(42)
np.random.seed(42)

perm = torch.randperm(dino_feat.shape[0])
dino_feat_perm = dino_feat[perm]

dino_model3 = VQVAE_GAT_DINOv2(
    n_genes=n_genes,
    **{k: v for k, v in BASE_MODEL_PARAMS.items() if k != "final_embedding_dim"},
    **dino_params,
    use_late_fusion=False,
).to(device)

dino_model3, _ = train_dino_gated_model(
    dino_model3,
    [data.to(device)],
    [dino_feat_perm],
    device,
    epochs_stage1=20,
    epochs_stage2=30,
    epochs_stage3=10,
    lambda_spatial=0.05,
    lambda_gate=1e-2,
    lambda_late_gate=0.0,
)

dino_model3.eval()
with torch.no_grad():
    output = dino_model3.forward(
        data.x.to(device),
        data.edge_index.to(device),
        data.edge_attr.to(device),
        img_features=dino_feat_perm.to(device),
    )
    emb_perm = output["embedding"]
    gate_betas_perm = output.get("dino_gate_betas", {})

emb_perm_np = emb_perm.cpu().numpy()

pred = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(emb_perm_np)
ari_perm = adjusted_rand_score(y_np[valid_mask], pred[valid_mask])
print(f"DINO-permuted ARI: {ari_perm:.4f}")
print(f"DINO-permuted embedding variance: {emb_perm_np.var():.6f}")

for level, beta in gate_betas_perm.items():
    beta_np = beta.cpu().numpy().flatten()
    print(
        f"  beta_L{level}: mean={np.mean(beta_np):.4f}, p95={np.percentile(beta_np, 95):.4f}"
    )

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"{'Config':<30} {'ARI':>10} {'Variance':>12}")
print("-" * 55)
print(
    f"{'Gene-only Baseline':<30} {ari_baseline:>10.4f} {emb_baseline_np.var():>12.6f}"
)
print(
    f"{'DINO-off (in DINO model)':<30} {ari_dino_off:>10.4f} {emb_dino_off_np.var():>12.6f}"
)
print(
    f"{'DINO-on (with features)':<30} {ari_dino_on:>10.4f} {emb_dino_on_np.var():>12.6f}"
)
print(
    f"{'DINO-permuted (misaligned)':<30} {ari_perm:>10.4f} {emb_perm_np.var():>12.6f}"
)

print("\nDiagnosis:")
if abs(ari_baseline - ari_dino_off) > 0.05:
    print("  [!] DINO-off != Baseline: Architecture mismatch or different init")

if ari_dino_on < ari_baseline - 0.05:
    print("  [!] DINO-on < Baseline: DINO features are hurting")
    if abs(ari_dino_on - ari_perm) < 0.03:
        print(
            "      -> DINO-on ~ DINO-perm: Likely injection init/scale issue, not alignment"
        )
    elif ari_perm < ari_dino_on:
        print(
            "      -> DINO-perm < DINO-on: Alignment likely OK, morphology may contain bad signal"
        )
    else:
        print("      -> DINO-perm >= DINO-on: Unexpected; check model carefully")
elif ari_dino_on > ari_baseline + 0.02:
    print("  [OK] DINO-on > Baseline: Multimodal integration is helping!")
    if ari_perm < ari_dino_on - 0.05:
        print("      -> DINO-perm << DINO-on: Confirms alignment is crucial (good!)")
else:
    print("  [~] DINO-on ~ Baseline: Multimodal integration is neutral")
