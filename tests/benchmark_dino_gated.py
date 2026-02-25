"""Runs benchmark training and evaluates slide-level results."""

import argparse
import glob
import numpy as np
import torch
import torch.nn.functional as F
import random
import json
from datetime import datetime
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from torch_geometric.data import Data as PyGData
import scanpy as sc
import os

import sys

sys.path.insert(0, ".")
from model.model import VQVAE_GAT_HeatKernel
from model.model_dinov2 import VQVAE_GAT_DINOv2

_UNI2H_MODEL_CACHE = {"model": None, "transform": None}


def _load_uni2h_model(device="cuda"):

    if _UNI2H_MODEL_CACHE["model"] is not None:
        return _UNI2H_MODEL_CACHE["model"], _UNI2H_MODEL_CACHE["transform"]

    print("[UNI2-h] Loading model...")
    try:
        import timm
        from timm.data import resolve_data_config
        from torchvision import transforms

        local_ckpt = "model/DINOv2/UNI/assets/ckpts/uni2-h/pytorch_model.bin"
        if os.path.exists(local_ckpt):
            print(f"[UNI2-h] Using local checkpoint: {local_ckpt}")
            timm_kwargs = {
                "model_name": "vit_giant_patch14_224",
                "img_size": 224,
                "patch_size": 14,
                "depth": 24,
                "num_heads": 24,
                "init_values": 1e-5,
                "embed_dim": 1536,
                "mlp_ratio": 2.66667 * 2,
                "num_classes": 0,
                "no_embed_class": True,
                "mlp_layer": timm.layers.SwiGLUPacked,
                "act_layer": torch.nn.SiLU,
                "reg_tokens": 8,
                "dynamic_img_size": True,
            }
            model = timm.create_model(**timm_kwargs)
            model.load_state_dict(
                torch.load(local_ckpt, map_location="cpu", weights_only=True),
                strict=True,
            )
        else:

            print(
                "[UNI2-h] Local checkpoint not found, downloading from HuggingFace..."
            )
            model = timm.create_model(
                "hf-hub:MahmoodLab/UNI2-h", pretrained=True, num_classes=0
            )

        data_config = resolve_data_config(model.pretrained_cfg, model=model)
        mean = data_config.get("mean", (0.485, 0.456, 0.406))
        std = data_config.get("std", (0.229, 0.224, 0.225))

        transform = transforms.Compose(
            [
                transforms.Resize(
                    (224, 224), interpolation=transforms.InterpolationMode.BICUBIC
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
        print(f"[UNI2-h] Transform: Resize(224) + Normalize(mean={mean}, std={std})")

        model = model.to(device)
        model.eval()

        _UNI2H_MODEL_CACHE["model"] = model
        _UNI2H_MODEL_CACHE["transform"] = transform
        print(f"[UNI2-h] Model loaded successfully (device: {device})")
        return model, transform

    except Exception as e:
        print(f"[UNI2-h] Failed to load model: {e}")
        print("[UNI2-h] Please ensure timm is installed: pip install timm>=1.0.0")
        raise


def extract_uni2h_features(
    adata,
    slide_name,
    cache_dir="data/img_features_cache",
    device="cuda",
    context_scale=4.0,
    batch_size=32,
    save_debug_overlay=False,
):

    from PIL import Image, ImageDraw

    model, transform = _load_uni2h_model(device)

    spatial_key = (
        list(adata.uns["spatial"].keys())[0]
        if slide_name not in adata.uns["spatial"]
        else slide_name
    )
    spatial_info = adata.uns["spatial"][spatial_key]

    hires_img = spatial_info["images"]["hires"]
    scale_factor = spatial_info["scalefactors"]["tissue_hires_scalef"]
    spot_diameter = spatial_info["scalefactors"]["spot_diameter_fullres"] * scale_factor

    if hires_img.max() <= 1.0:
        hires_img = (hires_img * 255).astype(np.uint8)
    img_pil = Image.fromarray(hires_img)
    img_h, img_w = hires_img.shape[:2]

    coords_fullres = np.array(adata.obsm["spatial"])
    coords_hires = coords_fullres * scale_factor

    hires_patch_size = int(spot_diameter * context_scale)

    if hires_patch_size % 2 == 1:
        hires_patch_size += 1
    half_patch = hires_patch_size // 2

    print(f"[UNI2-h] Extracting features for {len(coords_hires)} spots...")
    print(
        f"  Image: {img_w}x{img_h}, scale: {scale_factor:.4f}, spot_d: {spot_diameter:.1f}px, patch: {hires_patch_size}px"
    )

    if save_debug_overlay:
        debug_img = img_pil.copy()
        draw = ImageDraw.Draw(debug_img)

        sample_idx = np.random.choice(
            len(coords_hires), min(200, len(coords_hires)), replace=False
        )
        for idx in sample_idx:
            x, y = coords_hires[idx]
            r = spot_diameter / 2
            draw.ellipse([x - r, y - r, x + r, y + r], outline="red", width=2)
        debug_path = os.path.join(cache_dir, f"{slide_name}_debug_overlay.png")
        debug_img.save(debug_path)
        print(f"  [DEBUG] Saved spot overlay to {debug_path}")

    padded_img = Image.new("RGB", (img_w + 2 * half_patch, img_h + 2 * half_patch))

    img_np = np.array(img_pil)
    padded_np = np.pad(
        img_np,
        ((half_patch, half_patch), (half_patch, half_patch), (0, 0)),
        mode="reflect",
    )
    padded_img = Image.fromarray(padded_np)

    coords_padded = coords_hires + half_patch

    all_features = []
    patches = []

    for i, (x, y) in enumerate(coords_padded):
        x, y = int(x), int(y)

        x1 = x - half_patch
        y1 = y - half_patch
        x2 = x + half_patch
        y2 = y + half_patch

        patch = padded_img.crop((x1, y1, x2, y2))

        patch_tensor = transform(patch)
        patches.append(patch_tensor)

        if len(patches) >= batch_size or i == len(coords_hires) - 1:
            batch = torch.stack(patches).to(device)
            with torch.inference_mode():
                features = model(batch)
            all_features.append(features.cpu())
            patches = []

    features = torch.cat(all_features, dim=0)

    barcodes = list(adata.obs_names)

    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{slide_name}_uni2h_features.pt")
    torch.save(
        {
            "features": features,
            "barcodes": barcodes,
            "slide_name": slide_name,
            "patch_size": hires_patch_size,
            "scale_factor": scale_factor,
        },
        cache_path,
    )

    print(f"[UNI2-h] Saved {features.shape} features to {cache_path}")
    return features


BASE_MODEL_PARAMS = {
    "latent_dim": 64,
    "codebook_size": 256,
    "commitment_cost": 0.1,
    "encoder_hidden_dims": [1024, 512],
    "decoder_hidden_dims": [512, 1024],
    "gat_hidden_dims": [64, 32, 32],
    "gat_heads": [4, 4, 4],
    "final_embedding_dim": 64,
    "ema_decay": 0.95,
    "dropout": 0.1,
}

DINO_FEATURE_DIM = 1536


def preprocess_features(x):

    total = x.sum(axis=1, keepdims=True)
    target = np.median(total)
    x_norm = x / (total + 1e-8) * target
    return np.log1p(x_norm)


def build_graph_from_coords(coords):

    knn = NearestNeighbors(n_neighbors=min(8, len(coords)), n_jobs=-1).fit(coords)
    dists, idxs = knn.kneighbors(coords)
    rows, cols, heat_weights = [], [], []

    nbr_dists = dists[:, 1:]
    sigma = float(np.mean(nbr_dists)) if nbr_dists.size > 0 else 1.0
    sigma = sigma + 1e-8

    for i in range(len(coords)):
        for j, d in zip(idxs[i, 1:], dists[i, 1:]):
            rows.extend([i, j])
            cols.extend([j, i])
            w = np.exp(-(d**2) / (2 * sigma**2))
            heat_weights.extend([w, w])

    edge_index = torch.tensor([rows, cols], dtype=torch.long)
    edge_attr = torch.tensor(heat_weights, dtype=torch.float32)
    return edge_index, edge_attr


def _to_str_list(ids):

    out = []
    for s in ids:
        if isinstance(s, bytes):
            out.append(s.decode("utf-8"))
        elif hasattr(s, "decode"):
            out.append(s.decode("utf-8"))
        else:
            out.append(str(s))
    return out


def load_dino_features(
    slide_id,
    cache_dir="data/img_features_cache",
    expected_n_spots=None,
    obs_names=None,
    expected_dim=1536,
    adata=None,
    auto_extract=True,
    device="cuda",
):

    slide_name = slide_id.split("/")[-1].replace(".h5ad", "").replace("\\", "/")
    slide_name = slide_name.split("/")[-1]

    possible_paths = [
        os.path.join(cache_dir, f"{slide_name}.pt"),
        os.path.join(cache_dir, f"{slide_name}_features.pt"),
        os.path.join(cache_dir, f"{slide_name}_uni2h_features.pt"),
        os.path.join(cache_dir, f"{slide_name}_dino_features.pt"),
        os.path.join(cache_dir, f"{slide_name}_dinov2_features.pt"),
    ]

    for path in possible_paths:
        if os.path.exists(path):

            obj = torch.load(path, map_location="cpu", weights_only=False)
            spot_ids = None

            if isinstance(obj, dict):

                spot_ids = None
                for key in ["spot_ids", "barcodes", "obs_names", "barcode"]:
                    if key in obj and obj[key] is not None:
                        spot_ids = obj[key]
                        break

                features = None
                for key in ["features", "embeddings", "feat", "emb", "x"]:
                    if key in obj and obj[key] is not None:
                        features = obj[key]
                        break

                if features is None:

                    for v in obj.values():
                        if isinstance(v, torch.Tensor) and v.dim() == 2:
                            features = v
                            break
                if features is None:
                    raise ValueError(
                        f"Could not find features tensor in dict: {list(obj.keys())}"
                    )
            else:
                features = obj

            if not isinstance(features, torch.Tensor):
                features = torch.tensor(features)
            features = features.float()
            assert (
                features.dim() == 2
            ), f"Expected (n_spots, dim), got {tuple(features.shape)}"

            assert features.shape[1] == expected_dim, (
                f"Expected DINO dim {expected_dim}, got {features.shape[1]}. "
                f"Check if cache matches model (UNI2-h=1536, vanilla DINOv2=768)."
            )

            if spot_ids is not None and obs_names is not None:
                if isinstance(spot_ids, torch.Tensor):
                    spot_ids = spot_ids.cpu().numpy()

                spot_ids = _to_str_list(spot_ids)
                obs_names_list = _to_str_list(obs_names)

                if len(spot_ids) != len(obs_names_list):
                    raise ValueError(
                        f"Spot id count mismatch for {slide_name}: "
                        f"{len(spot_ids)} cached vs {len(obs_names_list)} in adata."
                    )

                idx_map = {sid: i for i, sid in enumerate(spot_ids)}
                missing = [s for s in obs_names_list if s not in idx_map]
                if missing:
                    raise ValueError(
                        f"Cached DINO spot ids missing {len(missing)} entries for {slide_name}; "
                        "re-extract with consistent ordering."
                    )

                order = [idx_map[s] for s in obs_names_list]
                features = features[order]

            if expected_n_spots is not None:
                assert features.shape[0] == expected_n_spots, (
                    f"DINO feature mismatch for {slide_name}! "
                    f"Expected {expected_n_spots} spots, got {features.shape[0]}. "
                    f"This will silently corrupt results. Re-extract features in correct order."
                )

            return features

    if auto_extract and adata is not None:
        print(
            f"[load_dino_features] Cache not found for {slide_name}, extracting with UNI2-h..."
        )
        try:

            features = extract_uni2h_features(
                adata,
                slide_name,
                cache_dir=cache_dir,
                device=device,
                save_debug_overlay=True,
            )
            return features
        except Exception as e:
            print(f"[load_dino_features] Auto-extraction failed: {e}")
            return None

    return None


def adata_to_pyg(adata, x_array, precomputed=None) -> PyGData:

    coords = np.array(adata.obsm["spatial"])

    if precomputed is None:
        edge_index, edge_attr = build_graph_from_coords(coords)
        y = None
        if "sce.layer_guess" in adata.obs:
            labels = adata.obs["sce.layer_guess"].astype(str)
            valid_mask = (labels != "NA") & (labels != "nan") & (labels != "None")
            codes = np.full(len(labels), -1, dtype=np.int64)
            unique_labels = labels[valid_mask].unique()
            for i, l in enumerate(unique_labels):
                codes[labels == l] = i
            y = torch.tensor(codes, dtype=torch.long)
    else:
        edge_index = precomputed["edge_index"]
        edge_attr = precomputed["edge_attr"]
        y = precomputed.get("y")

    if edge_attr.dim() == 1:
        edge_attr = edge_attr.unsqueeze(-1)
    x = torch.tensor(x_array, dtype=torch.float32)

    data = PyGData(x=x, edge_index=edge_index, edge_attr=edge_attr)
    if y is not None:
        data.y = y
    return data


def train_gene_only_model(
    model,
    train_datas,
    device,
    epochs_stage1=40,
    epochs_stage2=60,
    epochs_stage3=20,
    lambda_spatial=0.05,
    lambda_var=1e-3,
    target_var=1e-2,
):

    device_obj = torch.device(device)
    train_datas = [data.to(device_obj) for data in train_datas]
    model = model.to(device_obj)

    total_steps = 0
    n_slides = len(train_datas)

    for param in model.gat_layers.parameters():
        param.requires_grad = False
    for param in model.final_projection.parameters():
        param.requires_grad = False

    optim1 = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3,
        weight_decay=1e-4,
    )

    model.train()
    for epoch in range(epochs_stage1):
        for data in train_datas:
            optim1.zero_grad()
            output = model(data.x, data.edge_index, data.edge_attr)
            recon_loss = F.mse_loss(output["x_recon"], data.x)
            loss = recon_loss + output["vq_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim1.step()
            total_steps += 1

    for param in model.parameters():
        param.requires_grad = True

    for param in model.encoder.parameters():
        param.requires_grad = False
    for param in model.quantizer.parameters():
        param.requires_grad = False
    for param in model.decoder.parameters():
        param.requires_grad = False
    for param in model.final_projection.parameters():
        param.requires_grad = False
    model.quantizer.update_ema = False

    optim2 = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3,
        weight_decay=1e-4,
    )

    for epoch in range(epochs_stage2):
        model.train()
        model.encoder.eval()
        model.quantizer.eval()
        model.decoder.eval()

        for data in train_datas:
            optim2.zero_grad()
            output = model(data.x, data.edge_index, data.edge_attr)

            if lambda_spatial > 0:
                edge_w = data.edge_attr.squeeze(-1)
                spatial_loss = model.compute_spatial_loss(
                    output["h_gene"], data.edge_index, edge_w
                )
            else:
                spatial_loss = torch.tensor(0.0, device=device_obj)

            if lambda_var > 0:
                emb_var = output["h_gene"].var(dim=0, unbiased=False).mean()
                var_loss = F.relu(target_var - emb_var)
            else:
                var_loss = torch.tensor(0.0, device=device_obj)

            loss = lambda_spatial * spatial_loss + lambda_var * var_loss

            if loss.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim2.step()
                total_steps += 1

    for param in model.parameters():
        param.requires_grad = True
    model.quantizer.update_ema = True

    optim3 = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    model.train()
    for epoch in range(epochs_stage3):
        for data in train_datas:
            optim3.zero_grad()
            output = model(data.x, data.edge_index, data.edge_attr)
            recon_loss = F.mse_loss(output["x_recon"], data.x)
            vq_loss = output["vq_loss"]

            if lambda_spatial > 0:
                edge_w = data.edge_attr.squeeze(-1)
                spatial_loss = model.compute_spatial_loss(
                    output["h_gene"], data.edge_index, edge_w
                )
            else:
                spatial_loss = torch.tensor(0.0, device=device_obj)

            if lambda_var > 0:
                emb_var = output["h_gene"].var(dim=0, unbiased=False).mean()
                var_loss = F.relu(target_var - emb_var)
            else:
                var_loss = torch.tensor(0.0, device=device_obj)

            loss = (
                recon_loss
                + vq_loss
                + lambda_spatial * spatial_loss
                + lambda_var * var_loss
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim3.step()
            total_steps += 1

    return model, total_steps


def train_dino_gated_model(
    model,
    train_datas,
    train_dino_features,
    device,
    epochs_stage1=40,
    epochs_stage2=60,
    epochs_stage3=20,
    lambda_spatial=0.05,
    lambda_cross_modal=0.0,
    lambda_gate=0.001,
    lambda_late_gate=0.001,
    lambda_var=1e-3,
    target_var=1e-2,
):

    device_obj = torch.device(device)
    train_datas = [data.to(device_obj) for data in train_datas]
    train_dino_features = [
        f.to(device_obj) if f is not None else None for f in train_dino_features
    ]
    model = model.to(device_obj)

    total_steps = 0

    for param in model.gat_layers.parameters():
        param.requires_grad = False
    if hasattr(model, "dino_gates"):
        for gate in model.dino_gates.values():
            for param in gate.parameters():
                param.requires_grad = False
    for param in model.gated_fusion.parameters():
        param.requires_grad = False
    for param in model.img_projection.parameters():
        param.requires_grad = False

    optim1 = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3,
        weight_decay=1e-4,
    )

    model.train()
    for epoch in range(epochs_stage1):
        for data in train_datas:
            optim1.zero_grad()
            output = model(data.x, data.edge_index, data.edge_attr, img_features=None)
            recon_loss = F.mse_loss(output["x_recon"], data.x)
            loss = recon_loss + output["vq_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim1.step()
            total_steps += 1

    for param in model.parameters():
        param.requires_grad = True

    for param in model.encoder.parameters():
        param.requires_grad = False
    for param in model.quantizer.parameters():
        param.requires_grad = False
    for param in model.decoder.parameters():
        param.requires_grad = False

    for param in model.gated_fusion.parameters():
        param.requires_grad = False
    for param in model.img_projection.parameters():
        param.requires_grad = False
    model.quantizer.update_ema = False

    optim2 = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3,
        weight_decay=1e-4,
    )

    _checked_cap = False

    for epoch in range(epochs_stage2):
        model.train()
        model.encoder.eval()
        model.quantizer.eval()
        model.decoder.eval()

        for data, dino_feat in zip(train_datas, train_dino_features):
            optim2.zero_grad()
            output = model(
                data.x, data.edge_index, data.edge_attr, img_features=dino_feat
            )

            if not _checked_cap and dino_feat is not None:
                betas = output.get("dino_gate_betas", {})
                assert hasattr(model, "dino_max_beta"), (
                    "Model missing dino_max_beta; cap is not implemented. "
                    "Check model_dinov2.py stores dino_max_beta in __init__."
                )
                max_beta = model.dino_max_beta
                for lvl, b in betas.items():
                    max_val = float(b.max().detach().cpu())
                    assert (
                        max_val <= max_beta + 1e-4
                    ), f"beta cap violated at level {lvl}: max={max_val:.4f} > cap={max_beta}"
                _checked_cap = True

            if lambda_spatial > 0:
                spatial_loss = model.compute_spatial_loss(
                    output["h_gene"], data.edge_index, output["edge_weight"]
                )
            else:
                spatial_loss = torch.tensor(0.0, device=device_obj)

            if lambda_cross_modal > 0 and output["h_img"] is not None:
                cross_modal_loss = model.compute_cross_modal_loss(
                    output["h_gene"], output["h_img"]
                )
            else:
                cross_modal_loss = torch.tensor(0.0, device=device_obj)

            gate_reg_loss = output.get(
                "gate_reg_loss", torch.tensor(0.0, device=device_obj)
            )

            late_gate_reg = output.get(
                "late_fusion_gate_reg", torch.tensor(0.0, device=device_obj)
            )

            if lambda_var > 0:
                emb_var = output["h_gene"].var(dim=0, unbiased=False).mean()
                var_loss = F.relu(target_var - emb_var)
            else:
                var_loss = torch.tensor(0.0, device=device_obj)

            loss = (
                lambda_spatial * spatial_loss
                + lambda_cross_modal * cross_modal_loss
                + lambda_gate * gate_reg_loss
                + lambda_late_gate * late_gate_reg
                + lambda_var * var_loss
            )

            if loss.requires_grad:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim2.step()
                total_steps += 1

    for param in model.parameters():
        param.requires_grad = True
    model.quantizer.update_ema = True

    optim3 = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    model.train()
    for epoch in range(epochs_stage3):
        for data, dino_feat in zip(train_datas, train_dino_features):
            optim3.zero_grad()
            output = model(
                data.x, data.edge_index, data.edge_attr, img_features=dino_feat
            )

            recon_loss = F.mse_loss(output["x_recon"], data.x)
            vq_loss = output["vq_loss"]

            if lambda_spatial > 0:
                spatial_loss = model.compute_spatial_loss(
                    output["h_gene"], data.edge_index, output["edge_weight"]
                )
            else:
                spatial_loss = torch.tensor(0.0, device=device_obj)

            if lambda_cross_modal > 0 and output["h_img"] is not None:
                cross_modal_loss = model.compute_cross_modal_loss(
                    output["h_gene"], output["h_img"]
                )
            else:
                cross_modal_loss = torch.tensor(0.0, device=device_obj)

            gate_reg_loss = output.get(
                "gate_reg_loss", torch.tensor(0.0, device=device_obj)
            )
            late_gate_reg = output.get(
                "late_fusion_gate_reg", torch.tensor(0.0, device=device_obj)
            )

            if lambda_var > 0:
                emb_var = output["embedding"].var(dim=0, unbiased=False).mean()
                var_loss = F.relu(target_var - emb_var)
            else:
                var_loss = torch.tensor(0.0, device=device_obj)

            loss = (
                recon_loss
                + vq_loss
                + lambda_spatial * spatial_loss
                + lambda_cross_modal * cross_modal_loss
                + lambda_gate * gate_reg_loss
                + lambda_late_gate * late_gate_reg
                + lambda_var * var_loss
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim3.step()
            total_steps += 1

    return model, total_steps


def evaluate_model(
    model, test_data, device, k, dino_features=None, is_dino_model=False
):

    model.eval()
    test_data = test_data.to(device)
    if dino_features is not None:
        dino_features = dino_features.to(device)

    with torch.no_grad():
        if is_dino_model:
            output = model.forward(
                test_data.x, test_data.edge_index, test_data.edge_attr, dino_features
            )
            emb = output["embedding"]

            beta_stats = {}

            gate_betas = output.get("dino_gate_betas", {})
            for level, beta in gate_betas.items():
                beta_np = beta.cpu().numpy().flatten()
                beta_stats[f"beta_L{level}_mean"] = float(np.mean(beta_np))
                beta_stats[f"beta_L{level}_p95"] = float(np.percentile(beta_np, 95))

                beta_stats[f"beta_L{level}_pct_near_cap"] = float(
                    (beta_np > 0.24).mean() * 100
                )

            if output["gate_values"] is not None:
                gate_np = output["gate_values"].cpu().numpy().flatten()
                beta_stats["late_gate_mean"] = float(np.mean(gate_np))
                beta_stats["late_gate_p05"] = float(np.percentile(gate_np, 5))
                beta_stats["late_gate_pct_lt_0.5"] = float((gate_np < 0.5).mean() * 100)
        else:
            emb = model.get_embedding(
                test_data.x, test_data.edge_index, test_data.edge_attr
            )
            beta_stats = {}

        emb = emb.cpu().numpy()

    if not hasattr(test_data, "y") or test_data.y is None:

        return None, None, beta_stats

    y_np = test_data.y.cpu().numpy() if test_data.y.is_cuda else test_data.y.numpy()
    valid_mask = y_np >= 0

    if valid_mask.sum() == 0:
        return None, None, beta_stats

    pred = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(emb)
    ari = adjusted_rand_score(y_np[valid_mask], pred[valid_mask])
    nmi = normalized_mutual_info_score(y_np[valid_mask], pred[valid_mask])

    return ari, nmi, beta_stats


def main():
    parser = argparse.ArgumentParser(
        description="Phase A DINO Gated Injection Benchmark"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick test on 6 slides (2 per subject) instead of full LOSO",
    )
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    slide_paths = sorted(glob.glob("data/Visium_DLPFC/data/*.h5ad"))
    print(f"Found {len(slide_paths)} slides\n")

    adata_dict = {}
    preprocessed = {}
    dino_features_dict = {}

    for path in slide_paths:
        ad = sc.read_h5ad(path)
        adata_dict[path] = ad
        x = ad.X.toarray() if hasattr(ad.X, "toarray") else ad.X
        preprocessed[path] = preprocess_features(x.astype(np.float32))

        dino_feat = load_dino_features(
            path,
            expected_n_spots=ad.n_obs,
            obs_names=ad.obs_names,
            expected_dim=DINO_FEATURE_DIM,
            adata=ad,
            auto_extract=True,
            device=device,
        )
        dino_features_dict[path] = dino_feat
        if dino_feat is not None:
            print(f"  DINO features for {path.split('/')[-1]}: {dino_feat.shape} [OK]")

    slide_ids = list(preprocessed.keys())
    n_genes = preprocessed[slide_ids[0]].shape[1]

    graph_cache = {}
    for path, ad in adata_dict.items():
        coords = np.array(ad.obsm["spatial"])
        edge_index, edge_attr = build_graph_from_coords(coords)
        y = None
        if "sce.layer_guess" in ad.obs:
            labels = ad.obs["sce.layer_guess"].astype(str)
            valid_mask = (labels != "NA") & (labels != "nan") & (labels != "None")
            codes = np.full(len(labels), -1, dtype=np.int64)
            unique_labels = labels[valid_mask].unique()
            for i, l in enumerate(unique_labels):
                codes[labels == l] = i
            y = torch.tensor(codes, dtype=torch.long)
        graph_cache[path] = {"edge_index": edge_index, "edge_attr": edge_attr, "y": y}

    def get_name(path):
        return path.split("\\")[-1] if "\\" in path else path.split("/")[-1]

    def get_k(path):
        ad = adata_dict[path]
        labels = ad.obs["sce.layer_guess"].astype(str)
        valid = (labels != "NA") & (labels != "nan") & (labels != "None")
        return len(labels[valid].unique())

    slides_with_dino = [p for p in slide_paths if dino_features_dict[p] is not None]
    print(f"\n{len(slides_with_dino)}/{len(slide_paths)} slides have DINO features\n")

    if len(slides_with_dino) == 0:
        print("No DINO features found! Please run DINO feature extraction first.")
        print("Expected location: data/img_features_cache/*.pt")
        return

    if args.quick:

        test_slides = [
            [p for p in slide_paths if "151509" in p][0],
            [p for p in slide_paths if "151510" in p][0],
            [p for p in slide_paths if "151669" in p][0],
            [p for p in slide_paths if "151671" in p][0],
            [p for p in slide_paths if "151673" in p][0],
            [p for p in slide_paths if "151675" in p][0],
        ]
        test_slides = [p for p in test_slides if p in slides_with_dino]
        print(f"QUICK MODE: Testing on {len(test_slides)} slides\n")
    else:

        test_slides = slides_with_dino
        print(f"FULL LOSO: Testing on {len(test_slides)} slides\n")

    train_pool = test_slides if args.quick else slides_with_dino

    configs = [
        {
            "name": "Gene-only (baseline)",
            "use_dino": False,
        },
        {
            "name": "A1: Inject (λ=1e-2)",
            "use_dino": True,
            "use_late_fusion": False,
            "lambda_gate": 1e-2,
            "lambda_late_gate": 0.0,
            "lambda_cross_modal": 0.0,
        },
        {
            "name": "A1: Inject (λ=3e-2)",
            "use_dino": True,
            "use_late_fusion": False,
            "lambda_gate": 3e-2,
            "lambda_late_gate": 0.0,
            "lambda_cross_modal": 0.0,
        },
        {
            "name": "A2: Inject+Late (λ=1e-2)",
            "use_dino": True,
            "use_late_fusion": True,
            "lambda_gate": 1e-2,
            "lambda_late_gate": 1e-2,
            "lambda_cross_modal": 0.0,
        },
        {
            "name": "A2: Inject+Late (λ=3e-2)",
            "use_dino": True,
            "use_late_fusion": True,
            "lambda_gate": 3e-2,
            "lambda_late_gate": 3e-2,
            "lambda_cross_modal": 0.0,
        },
        {
            "name": "B1: LateFusion Only (g=0.95)",
            "use_dino": True,
            "use_late_fusion": True,
            "no_inject": True,
            "lambda_gate": 0.0,
            "lambda_late_gate": 3e-2,
            "lambda_cross_modal": 0.0,
            "late_fusion_init_bias": 3.0,
            "late_gate_threshold": 0.05,
        },
        {
            "name": "B2: LateFusion Only (g=0.99)",
            "use_dino": True,
            "use_late_fusion": True,
            "no_inject": True,
            "lambda_gate": 0.0,
            "lambda_late_gate": 5e-2,
            "lambda_cross_modal": 0.0,
            "late_fusion_init_bias": 5.0,
            "late_gate_threshold": 0.01,
        },
    ]

    dino_params = {
        "img_dim": DINO_FEATURE_DIM,
        "fused_dim": 64,
        "dino_inject_levels": [0, 1],
        "dino_gate_init_bias": -2.0,
        "dino_max_beta": 0.3,
        "use_gene_residual": False,
        "use_edge_mlp": False,
        "late_fusion_scalar_gate": True,
        "gat_dropout": 0.1,
        "late_gate_threshold": 0.05,
    }

    print("=" * 80)
    print("PHASE A/B: DINO INTEGRATION BENCHMARK")
    print("=" * 80)
    print(f"Training slides: {len(train_pool) - 1} per fold (DINO-only for fairness)")
    print(f"")
    print(f"A-configs: Residual injection + optional late fusion")
    print(f"  - Inject at levels {dino_params['dino_inject_levels']}")
    init_beta = (
        dino_params["dino_max_beta"]
        * torch.sigmoid(torch.tensor(dino_params["dino_gate_init_bias"])).item()
    )
    print(f"  - Initial β ≈ {init_beta:.3f} (max_beta={dino_params['dino_max_beta']})")
    print(f"")
    print(f"B-configs: Late fusion ONLY (no injection)")
    print(f"  - DINO has spatial autocorrelation but NOT layer-discriminative")
    print(f"  - Injection causes harmful boundary smoothing")
    print(f"  - Late fusion with very strong gene bias (g=0.95-0.99)")
    print(f"")
    print(f"Common: SCALAR gate, LayerNorm-normalized DINO, variance loss")
    print("Stage 2: projection heads frozen for BOTH models (fair comparison)")
    print("NO CORAL/DANN - that's Phase B if needed")
    print("=" * 80 + "\n")

    results = {c["name"]: {} for c in configs}
    nmi_results = {c["name"]: {} for c in configs}
    beta_results = {c["name"]: {} for c in configs}
    steps_results = {c["name"]: [] for c in configs}

    for test_path in test_slides:
        slide_name = get_name(test_path)
        k = get_k(test_path)

        train_paths = [p for p in train_pool if p != test_path]

        train_feats = np.vstack([preprocessed[p] for p in train_paths])
        scaler = StandardScaler()
        scaler.fit(train_feats)
        scaled_features = {p: scaler.transform(preprocessed[p]) for p in slide_paths}

        print(f"\n--- {slide_name} (k={k}) ---")

        for config in configs:

            torch.manual_seed(42)
            np.random.seed(42)
            random.seed(42)

            train_datas = [
                adata_to_pyg(
                    adata_dict[p], scaled_features[p], precomputed=graph_cache[p]
                )
                for p in train_paths
            ]
            test_data = adata_to_pyg(
                adata_dict[test_path],
                scaled_features[test_path],
                precomputed=graph_cache[test_path],
            )

            if config["use_dino"]:

                model_dino_params = dict(dino_params)

                if config.get("no_inject", False):
                    model_dino_params["dino_inject_levels"] = []

                if "late_fusion_init_bias" in config:
                    model_dino_params["late_fusion_init_bias"] = config[
                        "late_fusion_init_bias"
                    ]
                if "late_gate_threshold" in config:
                    model_dino_params["late_gate_threshold"] = config[
                        "late_gate_threshold"
                    ]

                model = VQVAE_GAT_DINOv2(
                    n_genes=n_genes,
                    **{
                        k: v
                        for k, v in BASE_MODEL_PARAMS.items()
                        if k != "final_embedding_dim"
                    },
                    **model_dino_params,
                    use_late_fusion=config.get("use_late_fusion", True),
                ).to(device)

                train_dino = [dino_features_dict[p] for p in train_paths]
                test_dino = dino_features_dict[test_path]

                assert all(
                    f is not None for f in train_dino
                ), "Some training slides missing DINO features. Check cache."
                assert (
                    test_dino is not None
                ), f"Test slide {slide_name} missing DINO features."

                model, total_steps = train_dino_gated_model(
                    model,
                    train_datas,
                    train_dino,
                    device,
                    epochs_stage1=40,
                    epochs_stage2=60,
                    epochs_stage3=20,
                    lambda_spatial=0.05,
                    lambda_cross_modal=config.get("lambda_cross_modal", 0.0),
                    lambda_gate=config.get("lambda_gate", 1e-3),
                    lambda_late_gate=config.get("lambda_late_gate", 1e-3),
                    lambda_var=1e-3,
                    target_var=1e-2,
                )

                ari, nmi, betas = evaluate_model(
                    model,
                    test_data,
                    device,
                    k,
                    dino_features=test_dino,
                    is_dino_model=True,
                )
            else:

                model = VQVAE_GAT_HeatKernel(n_genes=n_genes, **BASE_MODEL_PARAMS).to(
                    device
                )

                model, total_steps = train_gene_only_model(
                    model,
                    train_datas,
                    device,
                    epochs_stage1=40,
                    epochs_stage2=60,
                    epochs_stage3=20,
                    lambda_spatial=0.05,
                    lambda_var=1e-3,
                    target_var=1e-2,
                )

                ari, nmi, betas = evaluate_model(
                    model, test_data, device, k, is_dino_model=False
                )

            if ari is not None:
                results[config["name"]][slide_name] = ari
            else:
                results[config["name"]][slide_name] = float("nan")

            if nmi is not None:
                nmi_results[config["name"]][slide_name] = nmi
            else:
                nmi_results[config["name"]][slide_name] = float("nan")

            beta_results[config["name"]][slide_name] = betas
            steps_results[config["name"]].append(total_steps)

            if betas:
                beta_parts = []
                for key in sorted(betas.keys()):
                    if "mean" in key:
                        short_key = key.replace("_mean", "").replace("beta_", "beta_")
                        beta_parts.append(f"{short_key}={betas[key]:.2f}")
                beta_str = ", ".join(beta_parts)
            else:
                beta_str = "N/A"

            ari_str = f"{ari:.4f}" if ari is not None else "N/A"
            print(f"  {config['name']:<26}: ARI={ari_str}, [{beta_str}]")

    print("\n" + "=" * 80)
    print("PHASE A BENCHMARK SUMMARY")
    print("=" * 80)

    print("\n--- Training Budget (optimizer steps) ---")
    for config in configs:
        steps = steps_results[config["name"]]
        if steps:
            print(f"  {config['name']:<26}: {int(np.mean(steps))} steps/fold")

    slide_names = [get_name(p).replace(".h5ad", "") for p in test_slides]

    print("\n--- ARI Results ---")
    if len(slide_names) <= 8:
        header = (
            f"{'Configuration':<28}"
            + "".join([f"{s[:8]:>10}" for s in slide_names])
            + f"{'Mean':>10}{'Std':>8}{'N':>5}"
        )
        print(f"\n{header}")
        print("-" * len(header))
        for config in configs:
            vals = np.array(
                [results[config["name"]].get(get_name(p), np.nan) for p in test_slides],
                dtype=float,
            )
            row = f"{config['name']:<28}"
            for v in vals:
                row += f"{v:>10.4f}" if np.isfinite(v) else f"{'N/A':>10}"
            n_valid = np.isfinite(vals).sum()
            row += f"{np.nanmean(vals):>10.4f}{np.nanstd(vals):>8.4f}{n_valid:>5}"
            print(row)
    else:

        print(f"\n{'Configuration':<28}{'Mean ARI':>12}{'Std':>10}{'N':>6}")
        print("-" * 56)
        for config in configs:
            vals = np.array(
                [results[config["name"]].get(get_name(p), np.nan) for p in test_slides],
                dtype=float,
            )
            n_valid = np.isfinite(vals).sum()
            print(
                f"{config['name']:<28}{np.nanmean(vals):>12.4f}{np.nanstd(vals):>10.4f}{n_valid:>6}"
            )

    print("\n--- DELTA FROM GENE-ONLY BASELINE ---")
    baseline_vals = np.array(
        [results["Gene-only (baseline)"].get(get_name(p), np.nan) for p in test_slides],
        dtype=float,
    )
    baseline_mean = np.nanmean(baseline_vals)

    for config in configs[1:]:
        vals = np.array(
            [results[config["name"]].get(get_name(p), np.nan) for p in test_slides],
            dtype=float,
        )

        mask = np.isfinite(vals) & np.isfinite(baseline_vals)
        if mask.sum() == 0:
            print(f"  {config['name']:<26}: delta=N/A (no valid pairs)")
            continue

        deltas = vals[mask] - baseline_vals[mask]
        delta = np.mean(deltas)
        delta_sem = (
            np.std(deltas, ddof=0) / np.sqrt(mask.sum()) if mask.sum() > 1 else 0
        )

        sig = "**" if abs(delta) > 2 * delta_sem and mask.sum() > 3 else ""
        pct = (
            delta / np.nanmean(baseline_vals[mask]) * 100
            if np.nanmean(baseline_vals[mask]) != 0
            else 0
        )
        print(
            f"  {config['name']:<26}: {delta:+.4f} ({pct:+.1f}%) [n={mask.sum()}] {sig}"
        )

    print("\n--- GATE VALUE ANALYSIS ---")
    print(
        "beta_L0, beta_L1 = DINO injection gates (should be ~0.1-0.3 if supplementary)"
    )
    print("late_gate = gene weight in fusion (should be >0.5 if gene-preferring)")
    print("")

    for config in configs[1:]:
        all_betas = beta_results[config["name"]]
        if not all_betas:
            continue

        agg = {}
        for slide_betas in all_betas.values():
            for key, val in slide_betas.items():
                if key not in agg:
                    agg[key] = []
                agg[key].append(val)

        print(f"  {config['name']}:")

        max_beta = dino_params.get("dino_max_beta", 0.3)
        near_cap_threshold = 0.8 * max_beta
        for level in ["L0", "L1"]:
            mean_key = f"beta_{level}_mean"
            p95_key = f"beta_{level}_p95"
            pct_key = f"beta_{level}_pct_near_cap"
            if mean_key in agg:
                mean_val = np.mean(agg[mean_key]) if mean_key in agg else 0
                p95_val = np.mean(agg[p95_key]) if p95_key in agg else 0
                pct_val = np.mean(agg[pct_key]) if pct_key in agg else 0

                status = (
                    "[!] NEAR CAP"
                    if p95_val > near_cap_threshold
                    else "[OK] supplementary"
                )
                print(
                    f"    beta_{level}: mean={mean_val:.3f}, p95={p95_val:.3f} (cap={max_beta}) %near_cap={pct_val:.1f}% {status}"
                )

        if "late_gate_mean" in agg:
            mean_val = np.mean(agg["late_gate_mean"])
            p05_val = np.mean(agg.get("late_gate_p05", [0]))
            pct_val = np.mean(agg.get("late_gate_pct_lt_0.5", [0]))
            status = "[!] IMG-DOMINANT" if p05_val < 0.5 else "[OK] gene-preferring"
            print(
                f"    late: mean={mean_val:.3f}, p05={p05_val:.3f}, %<{0.5}={pct_val:.1f}% {status}"
            )

    max_beta = dino_params.get("dino_max_beta", 0.3)
    near_cap_threshold = 0.8 * max_beta
    print(f"\n--- REVIEWER DIAGNOSTIC: Is DINO Supplementary? (cap={max_beta}) ---")
    for config in configs[1:]:
        all_betas = beta_results[config["name"]]
        if not all_betas:
            continue

        issues = []
        for slide_betas in all_betas.values():
            for key, val in slide_betas.items():
                if "p95" in key and val > near_cap_threshold:
                    issues.append(f"{key}={val:.2f} (near cap)")
                if "late_gate_p05" in key and val < 0.5:
                    issues.append(f"late_gate_low={val:.2f}")

        if issues:
            print(f"  [!] {config['name']}: hitting cap - {', '.join(issues[:3])}")
        else:
            print(
                f"  [OK] {config['name']}: DINO is supplementary (p95 < {near_cap_threshold:.2f} everywhere)"
            )

    def sanitize_for_json(obj):

        if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
            return None
        if isinstance(obj, np.floating):
            if np.isnan(obj) or np.isinf(obj):
                return None
            return float(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, dict):
            return {k: sanitize_for_json(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [sanitize_for_json(v) for v in obj]
        return obj

    results_file = (
        f'benchmark_dino_gated_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    )
    with open(results_file, "w") as f:
        payload = sanitize_for_json(
            {
                "mode": "quick" if args.quick else "full_loso",
                "n_test_slides": len(test_slides),
                "configs": [c["name"] for c in configs],
                "ari_results": results,
                "nmi_results": nmi_results,
                "beta_results": beta_results,
                "steps_results": {
                    k: (int(np.mean(v)) if len(v) else None)
                    for k, v in steps_results.items()
                },
                "params": {
                    "base_model": BASE_MODEL_PARAMS,
                    "dino": dino_params,
                    "dino_feature_dim": DINO_FEATURE_DIM,
                },
            }
        )
        json.dump(payload, f, indent=2)
    print(f"\nResults saved to {results_file}")


if __name__ == "__main__":
    main()
