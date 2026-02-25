"""Runs ablation variants and logs comparative metrics."""

import glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from torch_geometric.data import Data as PyGData
import scanpy as sc

import sys

sys.path.insert(0, ".")
from model.model import VQVAE_GAT_HeatKernel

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


def preprocess_features(x):

    total = x.sum(axis=1, keepdims=True)
    target = np.median(total)
    x_norm = x / (total + 1e-8) * target
    return np.log1p(x_norm)


def build_graph_from_coords(coords):

    knn = NearestNeighbors(n_neighbors=min(8, len(coords)), n_jobs=-1).fit(coords)
    dists, idxs = knn.kneighbors(coords)
    rows, cols, heat_weights = [], [], []
    sigma = np.mean(dists[:, 1:]) + 1e-8

    for i in range(len(coords)):
        for j, d in zip(idxs[i, 1:], dists[i, 1:]):
            rows.extend([i, j])
            cols.extend([j, i])
            w = np.exp(-(d**2) / (2 * sigma**2))
            heat_weights.extend([w, w])

    edge_index = torch.tensor([rows, cols], dtype=torch.long)
    edge_attr_heat = torch.tensor(heat_weights, dtype=torch.float32)
    edge_attr_binary = torch.ones_like(edge_attr_heat)
    return edge_index, edge_attr_heat, edge_attr_binary


def adata_to_pyg(adata, x_array, use_heat_kernel=True, precomputed=None) -> PyGData:
    coords = np.array(adata.obsm["spatial"])
    if precomputed is None:
        edge_index, edge_attr_heat, edge_attr_binary = build_graph_from_coords(coords)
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
        edge_attr_heat = precomputed["edge_attr_heat"]
        edge_attr_binary = precomputed["edge_attr_binary"]
        y = precomputed.get("y")

    edge_attr = edge_attr_heat if use_heat_kernel else edge_attr_binary

    if edge_attr.dim() == 1:
        edge_attr = edge_attr.unsqueeze(-1)
    x = torch.tensor(x_array, dtype=torch.float32)

    data = PyGData(x=x, edge_index=edge_index, edge_attr=edge_attr)
    if y is not None:
        data.y = y
    return data


class AblationModelWrapper(nn.Module):

    def __init__(self, base_model, bypass_vq=False, bypass_gat=False):
        super().__init__()
        self.model = base_model
        self.bypass_vq = bypass_vq
        self.bypass_gat = bypass_gat

    def forward(self, x, edge_index, edge_attr):

        z = self.model.encode(x)

        if self.bypass_vq:
            z_q = z
            vq_loss = torch.tensor(0.0, device=z.device)
            perplexity = torch.tensor(0.0, device=z.device)
            encoding_indices = torch.zeros(z.size(0), dtype=torch.long, device=z.device)
        else:
            z_q, vq_loss, perplexity, encoding_indices = self.model.quantize(z)

        x_recon = self.model.decode(z_q)

        if self.bypass_gat:

            embedding = z if self.bypass_vq else z_q
        else:
            embedding = self.model.gat_forward(z_q, edge_index, edge_attr)

        return {
            "x_recon": x_recon,
            "z": z,
            "z_q": z_q,
            "vq_loss": vq_loss,
            "perplexity": perplexity,
            "encoding_indices": encoding_indices,
            "embedding": embedding,
        }

    def get_embedding(self, x, edge_index, edge_attr):
        with torch.no_grad():
            output = self.forward(x, edge_index, edge_attr)
            return output["embedding"]


def train_ablation_model(
    model,
    train_datas,
    device,
    epochs_stage1=40,
    epochs_stage2=60,
    epochs_stage3=20,
    lambda_spatial=0.05,
    lambda_anchor=0.0,
    bypass_vq=False,
    bypass_gat=False,
):

    device_obj = torch.device(device)

    train_datas = [
        data.to(device_obj) if getattr(data.x, "device", None) != device_obj else data
        for data in train_datas
    ]
    assert hasattr(model, "quantizer") and hasattr(
        model.quantizer, "update_ema"
    ), "Model.quantizer must expose an update_ema flag for proper freezing."

    wrapped = AblationModelWrapper(
        model, bypass_vq=bypass_vq, bypass_gat=bypass_gat
    ).to(device_obj)

    for param in model.gat_layers.parameters():
        param.requires_grad = False
    for param in model.final_projection.parameters():
        param.requires_grad = False

    optim1 = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3,
        weight_decay=1e-4,
    )

    wrapped.train()
    for epoch in range(epochs_stage1):
        for data in train_datas:
            optim1.zero_grad()
            output = wrapped(data.x, data.edge_index, data.edge_attr)
            recon_loss = F.mse_loss(output["x_recon"], data.x)
            loss = recon_loss + (0.0 if bypass_vq else output["vq_loss"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim1.step()

    for param in model.parameters():
        param.requires_grad = True

    cached_stage2_latents = None
    if not bypass_gat:
        cached_stage2_latents = []
        model.quantizer.update_ema = False
        with torch.no_grad():
            model.encoder.eval()
            model.quantizer.eval()
            model.decoder.eval()
            for data in train_datas:
                z = model.encode(data.x)
                if bypass_vq:
                    z_base = z
                else:
                    z_base, _, _, _ = model.quantize(z)
                cached_stage2_latents.append(
                    {
                        "h_in": z_base.detach(),
                        "edge_index": data.edge_index,
                        "edge_attr": data.edge_attr,
                    }
                )

    if not bypass_gat:

        for param in model.encoder.parameters():
            param.requires_grad = False
        for param in model.quantizer.parameters():
            param.requires_grad = False
        for param in model.decoder.parameters():
            param.requires_grad = False
        model.quantizer.update_ema = False

        optim2 = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=1e-3,
            weight_decay=1e-4,
        )

        model.encoder.eval()
        model.quantizer.eval()
        model.decoder.eval()

        for epoch in range(epochs_stage2):
            for gat_layer in model.gat_layers:
                gat_layer.train()
            model.final_projection.train()

            for cached in cached_stage2_latents:
                optim2.zero_grad()
                embedding = model.gat_forward(
                    cached["h_in"], cached["edge_index"], cached["edge_attr"]
                )

                if lambda_spatial > 0:
                    spatial_loss = model.compute_spatial_loss(
                        embedding, cached["edge_index"], cached["edge_attr"]
                    )
                else:
                    spatial_loss = torch.tensor(0.0, device=device_obj)

                anchor_loss = torch.tensor(0.0, device=device_obj)
                if lambda_anchor > 0:
                    anchor_loss = F.mse_loss(embedding, cached["h_in"].detach())

                loss = lambda_spatial * spatial_loss + lambda_anchor * anchor_loss
                if loss.requires_grad:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optim2.step()

        for param in model.parameters():
            param.requires_grad = True
        model.quantizer.update_ema = True

    optim3 = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    wrapped.train()
    for epoch in range(epochs_stage3):
        for data in train_datas:
            optim3.zero_grad()
            output = wrapped(data.x, data.edge_index, data.edge_attr)

            recon_loss = F.mse_loss(output["x_recon"], data.x)
            vq_loss = output["vq_loss"]

            if lambda_spatial > 0 and not bypass_gat:
                spatial_loss = model.compute_spatial_loss(
                    output["embedding"], data.edge_index, data.edge_attr
                )
            else:
                spatial_loss = torch.tensor(0.0, device=device_obj)

            loss = recon_loss + vq_loss + lambda_spatial * spatial_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim3.step()

    return wrapped


def evaluate_model(wrapped, test_data, device, k):

    wrapped.eval()
    test_data = test_data.to(device)

    with torch.no_grad():
        emb = wrapped.get_embedding(
            test_data.x, test_data.edge_index, test_data.edge_attr
        )
        emb = emb.cpu().numpy()

    y_np = test_data.y.cpu().numpy() if test_data.y.is_cuda else test_data.y.numpy()
    valid_mask = y_np >= 0

    pred = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(emb)
    ari = adjusted_rand_score(y_np[valid_mask], pred[valid_mask])
    nmi = normalized_mutual_info_score(y_np[valid_mask], pred[valid_mask])
    return ari, nmi


def main():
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
    for path in slide_paths:
        ad = sc.read_h5ad(path)
        adata_dict[path] = ad
        x = ad.X.toarray() if hasattr(ad.X, "toarray") else ad.X
        preprocessed[path] = preprocess_features(x.astype(np.float32))

    slide_ids = list(preprocessed.keys())
    n_genes = preprocessed[slide_ids[0]].shape[1]

    graph_cache = {}
    for path, ad in adata_dict.items():
        coords = np.array(ad.obsm["spatial"])
        edge_index, edge_attr_heat, edge_attr_binary = build_graph_from_coords(coords)
        y = None
        if "sce.layer_guess" in ad.obs:
            labels = ad.obs["sce.layer_guess"].astype(str)
            valid_mask = (labels != "NA") & (labels != "nan") & (labels != "None")
            codes = np.full(len(labels), -1, dtype=np.int64)
            unique_labels = labels[valid_mask].unique()
            for i, l in enumerate(unique_labels):
                codes[labels == l] = i
            y = torch.tensor(codes, dtype=torch.long)
        graph_cache[path] = {
            "edge_index": edge_index,
            "edge_attr_heat": edge_attr_heat,
            "edge_attr_binary": edge_attr_binary,
            "y": y,
        }

    def get_name(path):
        return path.split("\\")[-1] if "\\" in path else path.split("/")[-1]

    def get_k(path):
        ad = adata_dict[path]
        labels = ad.obs["sce.layer_guess"].astype(str)
        valid = (labels != "NA") & (labels != "nan") & (labels != "None")
        return len(labels[valid].unique())

    configs = [
        {
            "name": "Full model",
            "use_heat_kernel": True,
            "lambda_spatial": 0.05,
            "lambda_anchor": 0.0,
            "bypass_vq": False,
            "bypass_gat": False,
        },
        {
            "name": "No spatial loss (λ=0, anchor)",
            "use_heat_kernel": True,
            "lambda_spatial": 0.0,
            "lambda_anchor": 0.1,
            "bypass_vq": False,
            "bypass_gat": False,
        },
        {
            "name": "No spatial loss (λ=0, no anchor)",
            "use_heat_kernel": True,
            "lambda_spatial": 0.0,
            "lambda_anchor": 0.0,
            "bypass_vq": False,
            "bypass_gat": False,
        },
        {
            "name": "No GAT (cluster z_q)",
            "use_heat_kernel": True,
            "lambda_spatial": 0.0,
            "lambda_anchor": 0.0,
            "bypass_vq": False,
            "bypass_gat": True,
        },
        {
            "name": "No VQ (GAT on z)",
            "use_heat_kernel": True,
            "lambda_spatial": 0.05,
            "lambda_anchor": 0.0,
            "bypass_vq": True,
            "bypass_gat": False,
        },
        {
            "name": "Binary edges (no heat-kernel)",
            "use_heat_kernel": False,
            "lambda_spatial": 0.05,
            "lambda_anchor": 0.0,
            "bypass_vq": False,
            "bypass_gat": False,
        },
    ]

    test_slides = [
        [p for p in slide_paths if "151509" in p][0],
        [p for p in slide_paths if "151510" in p][0],
        [p for p in slide_paths if "151669" in p][0],
        [p for p in slide_paths if "151671" in p][0],
        [p for p in slide_paths if "151673" in p][0],
        [p for p in slide_paths if "151675" in p][0],
    ]

    print("=" * 80)
    print("COMPONENT ABLATION STUDY (REAL MODEL)")
    print("=" * 80)

    results = {c["name"]: {} for c in configs}

    for test_path in test_slides:
        slide_name = get_name(test_path)
        k = get_k(test_path)
        train_paths = [p for p in slide_paths if p != test_path]

        train_feats = np.vstack([preprocessed[p] for p in train_paths])
        scaler = StandardScaler()
        scaler.fit(train_feats)
        scaled_features = {p: scaler.transform(preprocessed[p]) for p in slide_paths}

        print(f"\n--- {slide_name} (k={k}) ---")

        for config in configs:

            torch.manual_seed(42)
            np.random.seed(42)
            random.seed(42)

            use_heat = config["use_heat_kernel"]
            train_datas = [
                adata_to_pyg(
                    adata_dict[p],
                    scaled_features[p],
                    use_heat_kernel=use_heat,
                    precomputed=graph_cache[p],
                )
                for p in train_paths
            ]
            test_data = adata_to_pyg(
                adata_dict[test_path],
                scaled_features[test_path],
                use_heat_kernel=use_heat,
                precomputed=graph_cache[test_path],
            )

            model = VQVAE_GAT_HeatKernel(n_genes=n_genes, **BASE_MODEL_PARAMS).to(
                device
            )

            wrapped = train_ablation_model(
                model,
                train_datas,
                device,
                epochs_stage1=40,
                epochs_stage2=60,
                epochs_stage3=20,
                lambda_spatial=config["lambda_spatial"],
                lambda_anchor=config["lambda_anchor"],
                bypass_vq=config["bypass_vq"],
                bypass_gat=config["bypass_gat"],
            )

            ari, nmi = evaluate_model(wrapped, test_data, device, k)
            results[config["name"]][slide_name] = ari
            print(f"  {config['name']:<30}: ARI={ari:.4f}")

    print("\n" + "=" * 80)
    print("ABLATION SUMMARY (REAL MODEL)")
    print("=" * 80)

    slide_names = [get_name(p).replace(".h5ad", "") for p in test_slides]
    header = (
        f"{'Configuration':<32}"
        + "".join([f"{s:>10}" for s in slide_names])
        + f"{'Mean':>10}"
    )
    print(f"\n{header}")
    print("-" * len(header))

    for config in configs:
        vals = [results[config["name"]].get(get_name(p), 0) for p in test_slides]
        row = (
            f"{config['name']:<32}"
            + "".join([f"{v:>10.4f}" for v in vals])
            + f"{np.mean(vals):>10.4f}"
        )
        print(row)

    print("\n" + "-" * 80)
    print("DELTA FROM FULL MODEL")
    print("  Negative = removing component HURTS performance (component helps)")
    print("  Positive = removing component HELPS performance (component hurts)")
    print("-" * 80)
    full_mean = np.mean(
        [results["Full model"].get(get_name(p), 0) for p in test_slides]
    )
    for config in configs[1:]:
        vals = [results[config["name"]].get(get_name(p), 0) for p in test_slides]
        mean = np.mean(vals)
        delta = mean - full_mean
        if delta < 0:
            interpretation = "component helps"
        else:
            interpretation = "component hurts (or no effect)"
        print(
            f"  {config['name']:<30}: {delta:+.4f} ({delta/full_mean*100:+.1f}%) {interpretation}"
        )


if __name__ == "__main__":
    main()
