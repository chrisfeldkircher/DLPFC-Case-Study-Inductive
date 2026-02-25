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
    "data/Visium_DLPFC/data/151510.h5ad",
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


def train_with_dec(model, train_datas, train_dinos, device, config):

    model = model.to(device)
    train_datas = [d.to(device) for d in train_datas]
    train_dinos = [d.to(device) for d in train_dinos]

    gate_history = []

    epochs_stage1 = config.get("epochs_stage1", 40)
    epochs_stage2 = config.get("epochs_stage2", 60)
    epochs_stage3 = config.get("epochs_stage3", 40)
    lr_main = config.get("lr_main", 1e-4)
    lr_gate = config.get("lr_gate", 5e-4)
    lambda_spatial = config.get("lambda_spatial", 0.05)
    lambda_dec = config.get("lambda_dec", 1e-2)
    n_clusters = config.get("n_clusters", 7)

    model.freeze_gat()
    optim1 = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3,
        weight_decay=1e-4,
    )
    model.train()
    for epoch in range(epochs_stage1):
        for data, dino_feat in zip(train_datas, train_dinos):
            optim1.zero_grad()
            output = model(
                data.x, data.edge_index, data.edge_attr, img_features=dino_feat
            )
            loss = F.mse_loss(output["x_recon"], data.x) + output["vq_loss"]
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
        for data, dino_feat in zip(train_datas, train_dinos):
            optim2.zero_grad()
            output = model(
                data.x, data.edge_index, data.edge_attr, img_features=dino_feat
            )
            spatial_loss = model.compute_spatial_loss(
                output["h_gene"], data.edge_index, data.edge_attr.squeeze(-1)
            )
            loss = lambda_spatial * spatial_loss
            if loss.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim2.step()

    model.eval()
    all_embeddings = []
    with torch.no_grad():
        for data, dino_feat in zip(train_datas, train_dinos):
            output = model(
                data.x, data.edge_index, data.edge_attr, img_features=dino_feat
            )
            all_embeddings.append(output["embedding"].cpu().numpy())
    all_embeddings = np.vstack(all_embeddings)

    model.init_cluster_centers(all_embeddings, n_clusters, device)
    print(f"  Initialized {n_clusters} DEC cluster centers on z_fused")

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
        epoch_gate_vals = []

        for data, dino_feat in zip(train_datas, train_dinos):
            optim3.zero_grad()
            output = model(
                data.x, data.edge_index, data.edge_attr, img_features=dino_feat
            )

            recon_loss = F.mse_loss(output["x_recon"], data.x)
            vq_loss = output["vq_loss"]
            spatial_loss = model.compute_spatial_loss(
                output["h_gene"], data.edge_index, data.edge_attr.squeeze(-1)
            )

            dec_loss = model.compute_dec_loss(output["embedding"])

            loss = (
                recon_loss
                + vq_loss
                + lambda_spatial * spatial_loss
                + lambda_dec * dec_loss
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim3.step()

            gate_vals = output["gate_values"].detach().cpu().numpy().flatten()
            epoch_gate_vals.extend(gate_vals)

        gate_history.append(
            {
                "epoch": epoch,
                "mean": float(np.mean(epoch_gate_vals)),
                "std": float(np.std(epoch_gate_vals)),
                "p05": float(np.percentile(epoch_gate_vals, 5)),
                "p95": float(np.percentile(epoch_gate_vals, 95)),
            }
        )

        if epoch % 10 == 0 or epoch == epochs_stage3 - 1:
            print(
                f"    Epoch {epoch}: gate={np.mean(epoch_gate_vals):.4f} "
                f"[{np.percentile(epoch_gate_vals, 5):.3f}, {np.percentile(epoch_gate_vals, 95):.3f}], "
                f"dec_loss={dec_loss.item():.4f}"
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
    if valid_mask.sum() == 0:
        ari = float("nan")
    else:
        ari = adjusted_rand_score(y[valid_mask], pred[valid_mask])

    return {
        "ari": ari,
        "gate_mean": float(np.mean(gate_vals)),
        "gate_std": float(np.std(gate_vals)),
        "gate_p05": float(np.percentile(gate_vals, 5)),
        "gate_p95": float(np.percentile(gate_vals, 95)),
    }


print("\n" + "=" * 70)
print("ABLATION: DEC LOSS ON Z_FUSED (Gate Gets Gradient)")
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
    "late_fusion_init_bias": 1.0,
}

configs = [
    {
        "name": "D1: DEC + learnable gate (init=0.73)",
        "train_config": {
            "epochs_stage3": 60,
            "lr_main": 1e-4,
            "lr_gate": 5e-4,
            "lambda_dec": 1e-2,
            "n_clusters": 7,
        },
        "init_bias": 1.0,
    },
    {
        "name": "D2: DEC + learnable gate (init=0.50)",
        "train_config": {
            "epochs_stage3": 60,
            "lr_main": 1e-4,
            "lr_gate": 5e-4,
            "lambda_dec": 1e-2,
            "n_clusters": 7,
        },
        "init_bias": 0.0,
    },
    {
        "name": "D3: DEC + learnable gate (init=0.27)",
        "train_config": {
            "epochs_stage3": 60,
            "lr_main": 1e-4,
            "lr_gate": 5e-4,
            "lambda_dec": 1e-2,
            "n_clusters": 7,
        },
        "init_bias": -1.0,
    },
    {
        "name": "D4: Higher DEC weight (lambda=0.1)",
        "train_config": {
            "epochs_stage3": 60,
            "lr_main": 1e-4,
            "lr_gate": 5e-4,
            "lambda_dec": 0.1,
            "n_clusters": 7,
        },
        "init_bias": 1.0,
    },
]

for config in configs:
    print(f"\n{'='*70}")
    print(f"Config: {config['name']}")
    print(f"{'='*70}")

    results[config["name"]] = {"slides": {}, "gate_history": {}}

    for test_path in slide_paths:
        slide_name = os.path.basename(test_path).replace(".h5ad", "")
        train_paths = [p for p in slide_paths if p != test_path]

        print(
            f"\n  Test: {slide_name}, Train: {[os.path.basename(p).replace('.h5ad', '') for p in train_paths]}"
        )

        train_datas = [create_pyg_data(p) for p in train_paths]
        test_data = create_pyg_data(test_path)
        train_dinos = [dino_features[p] for p in train_paths]
        test_dino = dino_features[test_path]
        k = k_values[test_path]

        torch.manual_seed(42)
        np.random.seed(42)

        model_params = dict(dino_params_base)
        model_params["late_fusion_init_bias"] = config["init_bias"]

        model = VQVAE_GAT_DINOv2(
            n_genes=n_genes,
            **{
                k: v for k, v in BASE_MODEL_PARAMS.items() if k != "final_embedding_dim"
            },
            **model_params,
            use_late_fusion=True,
        )

        init_gate = torch.sigmoid(torch.tensor(config["init_bias"])).item()
        print(f"    Initial gate: {init_gate:.4f}")

        train_config = dict(config["train_config"])
        train_config["n_clusters"] = k

        model, gate_history = train_with_dec(
            model, train_datas, train_dinos, device, train_config
        )

        metrics = evaluate(model, test_data, test_dino, k)

        results[config["name"]]["slides"][slide_name] = metrics
        results[config["name"]]["gate_history"][slide_name] = gate_history

        if gate_history:
            start_gate = gate_history[0]["mean"]
            end_gate = gate_history[-1]["mean"]
            delta = end_gate - start_gate
            print(f"    Gate: {start_gate:.4f} -> {end_gate:.4f} (delta={delta:+.4f})")

        print(
            f"    ARI={metrics['ari']:.4f}, final_gate={metrics['gate_mean']:.4f} "
            f"[{metrics['gate_p05']:.3f}, {metrics['gate_p95']:.3f}]"
        )

print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"\n{'Config':<40} {'ARI':>8} {'Gate (end)':>12} {'Gate Delta':>12}")
print("-" * 75)

for config_name, data in results.items():
    aris = [m["ari"] for m in data["slides"].values() if not np.isnan(m["ari"])]
    gates = [m["gate_mean"] for m in data["slides"].values()]

    deltas = []
    for slide_name, history in data["gate_history"].items():
        if history:
            deltas.append(history[-1]["mean"] - history[0]["mean"])

    mean_ari = np.mean(aris) if aris else float("nan")
    mean_gate = np.mean(gates)
    mean_delta = np.mean(deltas) if deltas else 0

    print(f"{config_name:<40} {mean_ari:>8.4f} {mean_gate:>12.4f} {mean_delta:>+12.4f}")

print("\n--- Interpretation Guide ---")
print("Gate delta < 0: Gate moved toward MORE DINO (less gene)")
print("Gate delta > 0: Gate moved toward MORE GENE (less DINO)")
print("If delta < 0 and ARI high: DINO helps (via DEC clustering)")
print("If delta > 0 and ARI high: DINO hurts (gate learned to avoid it)")
print("If delta ≈ 0: DEC didn't provide enough signal, or optimal is at init")

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output_path = f"ablation_dec_fusion_{timestamp}.json"
with open(output_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\nResults saved to {output_path}")
