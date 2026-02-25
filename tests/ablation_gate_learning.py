"""Runs ablation variants and logs comparative metrics."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import scanpy as sc
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import json
from datetime import datetime
import os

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
print(f"Device: {device}")

slide_paths = [
    "data/Visium_DLPFC/data/151509.h5ad",
    "data/Visium_DLPFC/data/151669.h5ad",
]

print(f"\nLoading {len(slide_paths)} slides...")
adata_dict = {}
scaled_features = {}
graph_cache = {}
dino_features = {}
k_values = {}

for path in slide_paths:
    adata = sc.read_h5ad(path)
    slide_name = os.path.basename(path).replace(".h5ad", "")
    adata_dict[path] = adata

    x = adata.X.toarray() if hasattr(adata.X, "toarray") else adata.X
    x_prep = preprocess_features(x.astype(np.float32))

    edge_index, edge_attr = build_graph_from_coords(np.array(adata.obsm["spatial"]))
    graph_cache[path] = (edge_index, edge_attr)

    labels = adata.obs["sce.layer_guess"].astype(str)
    valid_mask = (labels != "NA") & (labels != "nan") & (labels != "None")
    unique_labels = labels[valid_mask].unique()
    k_values[path] = len(unique_labels)

    dino_feat = load_dino_features(
        path,
        expected_n_spots=adata.n_obs,
        obs_names=adata.obs_names,
        expected_dim=DINO_FEATURE_DIM,
    )
    dino_features[path] = dino_feat

    print(f"  {slide_name}: {adata.n_obs} spots, k={k_values[path]}")

all_features = []
for path in slide_paths:
    x = (
        adata_dict[path].X.toarray()
        if hasattr(adata_dict[path].X, "toarray")
        else adata_dict[path].X
    )
    all_features.append(preprocess_features(x.astype(np.float32)))
scaler = StandardScaler().fit(np.vstack(all_features))

for path in slide_paths:
    x = (
        adata_dict[path].X.toarray()
        if hasattr(adata_dict[path].X, "toarray")
        else adata_dict[path].X
    )
    scaled_features[path] = scaler.transform(preprocess_features(x.astype(np.float32)))

n_genes = scaled_features[slide_paths[0]].shape[1]


def create_pyg_data(path):

    edge_index, edge_attr = graph_cache[path]
    labels = adata_dict[path].obs["sce.layer_guess"].astype(str)
    valid_mask = (labels != "NA") & (labels != "nan") & (labels != "None")
    codes = np.full(len(labels), -1, dtype=np.int64)
    for i, l in enumerate(labels[valid_mask].unique()):
        codes[labels == l] = i

    from torch_geometric.data import Data as PyGData

    return PyGData(
        x=torch.tensor(scaled_features[path], dtype=torch.float32),
        edge_index=edge_index,
        edge_attr=edge_attr.unsqueeze(-1) if edge_attr.dim() == 1 else edge_attr,
        y=torch.tensor(codes, dtype=torch.long),
    )


def train_with_gate_tracking(model, train_data, dino_feat, device, config):

    model = model.to(device)
    train_data = train_data.to(device)
    dino_feat = dino_feat.to(device)

    gate_history = []

    epochs_stage1 = config.get("epochs_stage1", 40)
    epochs_stage2 = config.get("epochs_stage2", 60)
    epochs_stage3 = config.get("epochs_stage3", 20)
    lr_main = config.get("lr_main", 1e-4)
    lr_gate = config.get("lr_gate", lr_main)
    lambda_late_gate = config.get("lambda_late_gate", 0.0)
    lambda_spatial = config.get("lambda_spatial", 0.05)
    fixed_gate = config.get("fixed_gate", None)

    model.freeze_gat()
    optim1 = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3,
        weight_decay=1e-4,
    )
    model.train()
    for epoch in range(epochs_stage1):
        optim1.zero_grad()
        output = model(
            train_data.x,
            train_data.edge_index,
            train_data.edge_attr,
            img_features=dino_feat,
        )
        loss = F.mse_loss(output["x_recon"], train_data.x) + output["vq_loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim1.step()

    for param in model.parameters():
        param.requires_grad = True

    for param in model.encoder.parameters():
        param.requires_grad = False
    for param in model.decoder.parameters():
        param.requires_grad = False
    model.quantizer.update_ema = False
    for param in model.gated_fusion.parameters():
        param.requires_grad = False
    for param in model.img_projection.parameters():
        param.requires_grad = False

    optim2 = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3,
        weight_decay=1e-4,
    )
    model.train()
    for epoch in range(epochs_stage2):
        optim2.zero_grad()
        output = model(
            train_data.x,
            train_data.edge_index,
            train_data.edge_attr,
            img_features=dino_feat,
        )
        spatial_loss = model.compute_spatial_loss(
            output["h_gene"], train_data.edge_index, train_data.edge_attr.squeeze(-1)
        )
        loss = lambda_spatial * spatial_loss
        if loss.requires_grad:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim2.step()

    for param in model.parameters():
        param.requires_grad = True
    model.quantizer.update_ema = True

    gate_params = list(model.gated_fusion.parameters()) + list(
        model.img_projection.parameters()
    )
    gate_param_ids = set(id(p) for p in gate_params)
    other_params = [p for p in model.parameters() if id(p) not in gate_param_ids]

    optim3 = torch.optim.AdamW(
        [
            {"params": other_params, "lr": lr_main},
            {"params": gate_params, "lr": lr_gate},
        ],
        weight_decay=1e-4,
    )

    model.train()
    for epoch in range(epochs_stage3):
        optim3.zero_grad()

        if fixed_gate is not None:
            with torch.no_grad():

                target_bias = torch.logit(torch.tensor(fixed_gate)).item()
                model.gated_fusion.gate_out.bias.fill_(target_bias)
                model.gated_fusion.gate_out.weight.zero_()

        output = model(
            train_data.x,
            train_data.edge_index,
            train_data.edge_attr,
            img_features=dino_feat,
        )

        recon_loss = F.mse_loss(output["x_recon"], train_data.x)
        vq_loss = output["vq_loss"]
        spatial_loss = model.compute_spatial_loss(
            output["h_gene"], train_data.edge_index, train_data.edge_attr.squeeze(-1)
        )
        late_gate_reg = output.get(
            "late_fusion_gate_reg", torch.tensor(0.0, device=device)
        )

        loss = (
            recon_loss
            + vq_loss
            + lambda_spatial * spatial_loss
            + lambda_late_gate * late_gate_reg
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        if fixed_gate is None:
            optim3.step()

        gate_vals = output["gate_values"].detach().cpu().numpy().flatten()
        gate_history.append(
            {
                "epoch": epoch,
                "mean": float(np.mean(gate_vals)),
                "std": float(np.std(gate_vals)),
                "p05": float(np.percentile(gate_vals, 5)),
                "p95": float(np.percentile(gate_vals, 95)),
                "min": float(np.min(gate_vals)),
                "max": float(np.max(gate_vals)),
            }
        )

    return model, gate_history


def evaluate(model, test_data, dino_feat, k):

    model.eval()
    test_data = test_data.to(device)
    dino_feat = dino_feat.to(device)

    with torch.no_grad():
        output = model(
            test_data.x,
            test_data.edge_index,
            test_data.edge_attr,
            img_features=dino_feat,
        )
        embedding = output["embedding"].cpu().numpy()
        gate_vals = output["gate_values"].cpu().numpy().flatten()

    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    pred = kmeans.fit_predict(embedding)

    y = test_data.y.cpu().numpy()
    valid_mask = y >= 0
    ari = adjusted_rand_score(y[valid_mask], pred[valid_mask])

    return {
        "ari": ari,
        "gate_mean": float(np.mean(gate_vals)),
        "gate_std": float(np.std(gate_vals)),
        "gate_p05": float(np.percentile(gate_vals, 5)),
        "gate_p95": float(np.percentile(gate_vals, 95)),
    }


print("\n" + "=" * 70)
print("ABLATION: LATE FUSION GATE LEARNING")
print("=" * 70)

results = {}

dino_params_base = {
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

configs = [
    {
        "name": "B1: Baseline (lambda_late_gate=3e-2)",
        "train_config": {
            "epochs_stage3": 20,
            "lr_main": 1e-4,
            "lr_gate": 1e-4,
            "lambda_late_gate": 3e-2,
        },
    },
    {
        "name": "R1: No regularization (lambda_late_gate=0)",
        "train_config": {
            "epochs_stage3": 20,
            "lr_main": 1e-4,
            "lr_gate": 1e-4,
            "lambda_late_gate": 0.0,
        },
    },
    {
        "name": "R2: Gate learns (higher LR, more epochs)",
        "train_config": {
            "epochs_stage3": 60,
            "lr_main": 1e-4,
            "lr_gate": 1e-3,
            "lambda_late_gate": 0.0,
        },
    },
    {
        "name": "R3: Fixed gate (g=0.95, no learning)",
        "train_config": {
            "epochs_stage3": 20,
            "lr_main": 1e-4,
            "lr_gate": 1e-4,
            "lambda_late_gate": 0.0,
            "fixed_gate": 0.95,
        },
    },
    {
        "name": "R4: Fixed gate (g=0.80)",
        "train_config": {
            "epochs_stage3": 20,
            "lr_main": 1e-4,
            "lr_gate": 1e-4,
            "lambda_late_gate": 0.0,
            "fixed_gate": 0.80,
        },
    },
    {
        "name": "R5: Fixed gate (g=0.50)",
        "train_config": {
            "epochs_stage3": 20,
            "lr_main": 1e-4,
            "lr_gate": 1e-4,
            "lambda_late_gate": 0.0,
            "fixed_gate": 0.50,
        },
    },
]

for config in configs:
    print(f"\n--- {config['name']} ---")
    results[config["name"]] = {"slides": {}, "gate_history": {}}

    for test_path in slide_paths:
        slide_name = os.path.basename(test_path).replace(".h5ad", "")
        train_path = [p for p in slide_paths if p != test_path][0]

        train_data = create_pyg_data(train_path)
        test_data = create_pyg_data(test_path)
        train_dino = dino_features[train_path]
        test_dino = dino_features[test_path]
        k = k_values[test_path]

        torch.manual_seed(42)
        np.random.seed(42)
        model = VQVAE_GAT_DINOv2(
            n_genes=n_genes,
            **{
                k: v for k, v in BASE_MODEL_PARAMS.items() if k != "final_embedding_dim"
            },
            **dino_params_base,
            use_late_fusion=True,
        )

        model, gate_history = train_with_gate_tracking(
            model, train_data, train_dino, device, config["train_config"]
        )

        metrics = evaluate(model, test_data, test_dino, k)

        results[config["name"]]["slides"][slide_name] = metrics
        results[config["name"]]["gate_history"][slide_name] = gate_history

        print(
            f"  {slide_name}: ARI={metrics['ari']:.4f}, gate={metrics['gate_mean']:.4f} "
            f"[{metrics['gate_p05']:.3f}, {metrics['gate_p95']:.3f}]"
        )

print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"\n{'Config':<45} {'ARI':>8} {'Gate Mean':>10} {'Gate Range':>15}")
print("-" * 80)

for config_name, data in results.items():
    aris = [m["ari"] for m in data["slides"].values()]
    gates = [m["gate_mean"] for m in data["slides"].values()]
    gate_p05s = [m["gate_p05"] for m in data["slides"].values()]
    gate_p95s = [m["gate_p95"] for m in data["slides"].values()]

    mean_ari = np.mean(aris)
    mean_gate = np.mean(gates)
    gate_range = f"[{np.mean(gate_p05s):.3f}, {np.mean(gate_p95s):.3f}]"

    print(f"{config_name:<45} {mean_ari:>8.4f} {mean_gate:>10.4f} {gate_range:>15}")

print("\n--- Gate Evolution (R2: Gate learns) ---")
r2_history = results.get("R2: Gate learns (higher LR, more epochs)", {}).get(
    "gate_history", {}
)
for slide_name, history in r2_history.items():
    if history:
        start = history[0]
        end = history[-1]
        print(
            f"  {slide_name}: gate {start['mean']:.4f} -> {end['mean']:.4f} "
            f"(delta={end['mean']-start['mean']:+.4f})"
        )

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_path = f"ablation_gate_learning_{timestamp}.json"
with open(output_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved to {output_path}")
