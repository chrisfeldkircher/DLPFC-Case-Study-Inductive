"""Runs benchmark training and evaluates slide-level results."""

import argparse
import glob
import time
import numpy as np
import torch
import random
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data as PyGData
import pandas as pd
import scanpy as sc
from model.model import VQVAE_GAT_HeatKernel


def preprocess_features(x):

    total = x.sum(axis=1, keepdims=True)
    target = np.median(total)
    x_norm = x / (total + 1e-8) * target
    return np.log1p(x_norm)


def adata_to_pyg(adata, x_array) -> PyGData:

    coords = np.array(adata.obsm["spatial"])
    from sklearn.neighbors import NearestNeighbors

    knn = NearestNeighbors(n_neighbors=min(8, len(coords))).fit(coords)
    dists, idxs = knn.kneighbors(coords)
    rows, cols, weights = [], [], []
    sigma = np.mean(dists[:, 1:]) + 1e-8
    for i in range(len(coords)):
        for j, d in zip(idxs[i, 1:], dists[i, 1:]):
            rows.extend([i, j])
            cols.extend([j, i])
            w = np.exp(-(d**2) / (2 * sigma**2))
            weights.extend([w, w])
    edge_index = torch.tensor([rows, cols], dtype=torch.long)
    edge_attr = torch.tensor(weights, dtype=torch.float32)
    x = torch.tensor(x_array, dtype=torch.float32)
    y = None
    if "sce.layer_guess" in adata.obs:
        labels = adata.obs["sce.layer_guess"].astype(str)
        valid_mask = (labels != "NA") & (labels != "nan") & (labels != "None")
        codes = np.full(len(labels), -1, dtype=np.int64)
        unique_labels = labels[valid_mask].unique()
        for i, l in enumerate(unique_labels):
            codes[labels == l] = i
        y = torch.tensor(codes, dtype=torch.long)
    data = PyGData(x=x, edge_index=edge_index, edge_attr=edge_attr)
    if y is not None:
        data.y = y
    return data


def train_model(train_datas, n_genes, device, epochs=50, lr=1e-3, lambda_spatial=0.05):
    model = VQVAE_GAT_HeatKernel(
        n_genes=n_genes,
        latent_dim=64,
        codebook_size=256,
        commitment_cost=0.1,
        gat_hidden_dims=[64, 32, 32],
        gat_heads=[4, 4, 4],
        final_embedding_dim=64,
        ema_decay=0.95,
        dropout=0.1,
    ).to(device)

    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    for epoch in range(epochs):
        total = 0.0
        for data in train_datas:
            data = data.to(device)
            metrics = model.train_epoch(
                data,
                optim,
                lambda_recon=1.0,
                lambda_vq=1.0,
                lambda_spatial=lambda_spatial,
                grad_clip=1.0,
                device=device,
            )
            total += metrics["total"]
        if (epoch + 1) % max(1, epochs // 5) == 0:
            print(f"      Epoch {epoch+1}/{epochs} loss={total/len(train_datas):.4f}")
    return model


def evaluate(model, test_data, device, k, seeds=[0, 1, 2, 3, 4]):

    model.eval()
    test_pyg = test_data.to(device)

    with torch.no_grad():
        emb = (
            model.get_embedding(test_pyg.x, test_pyg.edge_index, test_pyg.edge_attr)
            .cpu()
            .numpy()
        )

    y_np = test_data.y.cpu().numpy() if test_data.y.is_cuda else test_data.y.numpy()
    valid_mask = y_np >= 0

    results = []
    for seed in seeds:
        kmeans = KMeans(n_clusters=k, n_init=20, random_state=seed)
        pred = kmeans.fit_predict(emb)
        ari = adjusted_rand_score(y_np[valid_mask], pred[valid_mask])
        nmi = normalized_mutual_info_score(y_np[valid_mask], pred[valid_mask])
        sil = silhouette_score(emb, pred, sample_size=min(5000, len(emb)))
        results.append({"seed": seed, "ari": ari, "nmi": nmi, "silhouette": sil})

    return results, emb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-glob", default="data/Visium_DLPFC/data/*.h5ad")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda-spatial", type=float, default=0.05)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--clusters-from-labels", action="store_true")
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Lambda_spatial: {args.lambda_spatial}")

    slide_paths = sorted(glob.glob(args.data_glob))
    print(f"Found {len(slide_paths)} slides")
    print("Preprocessing: normalize_total + log1p + StandardScaler")

    adata_dict = {}
    preprocessed = {}
    for path in slide_paths:
        ad = sc.read_h5ad(path)
        adata_dict[path] = ad
        x = ad.X.toarray() if hasattr(ad.X, "toarray") else ad.X
        preprocessed[path] = preprocess_features(x.astype(np.float32))

    slide_ids = list(preprocessed.keys())
    n_genes = preprocessed[slide_ids[0]].shape[1]

    k_dict = {}
    for sid in slide_ids:
        ad = adata_dict[sid]
        if args.clusters_from_labels and "sce.layer_guess" in ad.obs:
            labels = ad.obs["sce.layer_guess"].astype(str)
            valid = (labels != "NA") & (labels != "nan") & (labels != "None")
            k_dict[sid] = len(labels[valid].unique())
        else:
            k_dict[sid] = 7

    all_results = []
    start_time = time.perf_counter()

    for fold_idx, test_sid in enumerate(slide_ids):
        slide_name = (
            test_sid.split("\\")[-1] if "\\" in test_sid else test_sid.split("/")[-1]
        )
        k = k_dict[test_sid]

        print(f"\n{'='*70}")
        print(f"FOLD {fold_idx+1}/{len(slide_ids)}: {slide_name} (k={k})")
        print("=" * 70)

        train_ids = [s for s in slide_ids if s != test_sid]

        train_feats = np.vstack([preprocessed[s] for s in train_ids])
        scaler = StandardScaler()
        scaler.fit(train_feats)

        train_datas = [
            adata_to_pyg(adata_dict[s], scaler.transform(preprocessed[s]))
            for s in train_ids
        ]
        test_data = adata_to_pyg(
            adata_dict[test_sid], scaler.transform(preprocessed[test_sid])
        )

        fold_start = time.perf_counter()
        model = train_model(
            train_datas,
            n_genes,
            device,
            epochs=args.epochs,
            lr=args.lr,
            lambda_spatial=args.lambda_spatial,
        )

        results, emb = evaluate(model, test_data, device, k, args.seeds)

        emb_var = np.mean(np.var(emb, axis=0))

        fold_time = time.perf_counter() - fold_start
        print(f"    Fold time: {fold_time/60:.1f} min")
        print(f"    Embedding variance: {emb_var:.6f}")

        mean_ari = np.mean([r["ari"] for r in results])
        std_ari = np.std([r["ari"] for r in results])
        mean_nmi = np.mean([r["nmi"] for r in results])
        print(f"    ARI: {mean_ari:.4f} +/- {std_ari:.4f}")
        print(f"    NMI: {mean_nmi:.4f}")

        for r in results:
            all_results.append(
                {
                    "slide": slide_name,
                    "k": k,
                    "seed": r["seed"],
                    "ari": r["ari"],
                    "nmi": r["nmi"],
                    "silhouette": r["silhouette"],
                    "emb_var": emb_var,
                }
            )

    total_time = time.perf_counter() - start_time
    print(f"\n{'='*70}")
    print("SUMMARY")
    print("=" * 70)

    df = pd.DataFrame(all_results)

    print("\nPer-slide results (mean over seeds):")
    print(
        f"{'Slide':<15} {'k':>3} {'ARI':>10} {'NMI':>10} {'Silhouette':>12} {'Emb Var':>12}"
    )
    print("-" * 70)

    for slide in df["slide"].unique():
        slide_df = df[df["slide"] == slide]
        print(
            f"{slide:<15} {slide_df['k'].iloc[0]:>3} "
            f"{slide_df['ari'].mean():>10.4f} {slide_df['nmi'].mean():>10.4f} "
            f"{slide_df['silhouette'].mean():>12.4f} {slide_df['emb_var'].iloc[0]:>12.6f}"
        )

    print(f"\n{'='*70}")
    print(f"Overall mean ARI: {df['ari'].mean():.4f} +/- {df['ari'].std():.4f}")
    print(f"Overall mean NMI: {df['nmi'].mean():.4f} +/- {df['nmi'].std():.4f}")
    print(f"Total time: {total_time/60:.1f} min")

    print("\nBy class count:")
    for k in sorted(df["k"].unique()):
        k_df = df[df["k"] == k]
        print(
            f"  k={k}: ARI={k_df['ari'].mean():.4f}, NMI={k_df['nmi'].mean():.4f} ({len(k_df)//5} slides)"
        )


if __name__ == "__main__":
    main()
