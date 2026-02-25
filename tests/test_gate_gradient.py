"""Lightweight test script for a focused behavior check."""

import torch
import torch.nn.functional as F
import numpy as np
import scanpy as sc
from sklearn.preprocessing import StandardScaler

import sys

sys.path.insert(0, ".")
from benchmark_dino_gated import (
    preprocess_features,
    build_graph_from_coords,
    adata_to_pyg,
    load_dino_features,
    BASE_MODEL_PARAMS,
    DINO_FEATURE_DIM,
)
from model.model_dinov2 import VQVAE_GAT_DINOv2

device = "cuda" if torch.cuda.is_available() else "cpu"

adata = sc.read_h5ad("data/Visium_DLPFC/data/151507.h5ad")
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
).to(device)

dino_feat = load_dino_features(
    "data/Visium_DLPFC/data/151507.h5ad",
    expected_n_spots=adata.n_obs,
    obs_names=adata.obs_names,
    expected_dim=DINO_FEATURE_DIM,
).to(device)

n_genes = data.x.shape[1]

dino_params = {
    "img_dim": DINO_FEATURE_DIM,
    "fused_dim": 64,
    "dino_inject_levels": [],
    "use_gene_residual": False,
    "use_edge_mlp": False,
    "late_fusion_scalar_gate": True,
    "gat_dropout": 0.1,
    "late_gate_threshold": 0.05,
    "late_fusion_init_bias": 3.0,
}

model = VQVAE_GAT_DINOv2(
    n_genes=n_genes,
    **{k: v for k, v in BASE_MODEL_PARAMS.items() if k != "final_embedding_dim"},
    **dino_params,
    use_late_fusion=True,
).to(device)

print("=== INITIAL STATE ===")
print(f"gate_out.bias: {model.gated_fusion.gate_out.bias.item():.4f}")
print(f"gate_out.weight norm: {model.gated_fusion.gate_out.weight.norm().item():.6f}")
init_gate = torch.sigmoid(model.gated_fusion.gate_out.bias).item()
print(f"Initial gate value: {init_gate:.4f}")

model.train()
output = model(data.x, data.edge_index, data.edge_attr, img_features=dino_feat)

gate_val = (
    output.get("late_fusion_gate", output.get("gate_values", torch.tensor([0.0])))
    .mean()
    .item()
)
print(f"\nGate value after forward: {gate_val:.4f}")
print(f"Output keys: {list(output.keys())}")

embedding = output["embedding"]

var_loss = -embedding.var(dim=0).mean()

print(f"\n=== GRADIENT CHECK ===")
var_loss.backward()

gate_bias_grad = model.gated_fusion.gate_out.bias.grad
gate_weight_grad = model.gated_fusion.gate_out.weight.grad

print(f"gate_out.bias.grad: {gate_bias_grad}")
print(
    f"gate_out.weight.grad norm: {gate_weight_grad.norm().item() if gate_weight_grad is not None else 'None'}"
)

if gate_bias_grad is not None and gate_bias_grad.abs() > 1e-10:
    print("\n[OK] Gate IS receiving gradients!")
    print(f"     Gradient magnitude: {gate_bias_grad.abs().item():.6f}")
else:
    print("\n[!] Gate has NO gradient - check computational graph!")

print(f"\n=== PARAMETER CHECK ===")
gate_params = list(model.gated_fusion.parameters())
print(f"Number of gated_fusion parameters: {len(gate_params)}")
for i, p in enumerate(gate_params):
    print(f"  Param {i}: shape={p.shape}, requires_grad={p.requires_grad}")
