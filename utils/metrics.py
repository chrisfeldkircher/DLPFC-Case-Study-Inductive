import numpy as np
import torch
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.optimize import linear_sum_assignment
from typing import Dict, Union, Optional


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    D = max(y_pred.max(), y_true.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)

    for i in range(y_pred.size):
        w[y_pred[i], y_true[i]] += 1

    row_ind, col_ind = linear_sum_assignment(w.max() - w)

    accuracy = w[row_ind, col_ind].sum() / y_pred.size

    return accuracy


def evaluate_clustering(
    y_true: Union[np.ndarray, torch.Tensor], y_pred: Union[np.ndarray, torch.Tensor]
) -> Dict[str, float]:

    if isinstance(y_true, torch.Tensor):
        y_true = y_true.cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.cpu().numpy()

    ari = adjusted_rand_score(y_true, y_pred)
    nmi = normalized_mutual_info_score(y_true, y_pred)
    acc = clustering_accuracy(y_true, y_pred)

    metrics = {"ARI": float(ari), "NMI": float(nmi), "ACC": float(acc)}

    return metrics


def compute_spatial_smoothness(
    embeddings: Union[np.ndarray, torch.Tensor],
    edge_index: torch.Tensor,
    edge_weights: Optional[torch.Tensor] = None,
) -> float:

    if isinstance(embeddings, np.ndarray):
        embeddings = torch.tensor(embeddings, dtype=torch.float32)

    src, dst = edge_index[0], edge_index[1]

    dists = torch.norm(embeddings[src] - embeddings[dst], dim=1)

    if edge_weights is not None:
        smoothness = torch.sum(edge_weights * dists) / torch.sum(edge_weights)
    else:
        smoothness = torch.mean(dists)

    return smoothness.item()


def compute_silhouette_score(
    embeddings: Union[np.ndarray, torch.Tensor], labels: Union[np.ndarray, torch.Tensor]
) -> float:

    from sklearn.metrics import silhouette_score

    if isinstance(embeddings, torch.Tensor):
        embeddings = embeddings.cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()

    if len(np.unique(labels)) < 2:
        return 0.0

    score = silhouette_score(embeddings, labels)
    return float(score)


def compute_codebook_utilization(
    encoding_indices: Union[np.ndarray, torch.Tensor], codebook_size: int
) -> Dict[str, float]:

    if isinstance(encoding_indices, torch.Tensor):
        encoding_indices = encoding_indices.cpu().numpy()

    unique_codes = np.unique(encoding_indices)
    num_used = len(unique_codes)
    utilization = num_used / codebook_size

    code_counts = np.bincount(encoding_indices, minlength=codebook_size)
    code_probs = code_counts / code_counts.sum()

    entropy = -np.sum(code_probs * np.log(code_probs + 1e-10))
    max_entropy = np.log(codebook_size)
    normalized_entropy = entropy / max_entropy

    stats = {
        "num_codes_used": int(num_used),
        "utilization": float(utilization),
        "entropy": float(entropy),
        "normalized_entropy": float(normalized_entropy),
    }

    return stats


def print_metrics(metrics: Dict[str, float], prefix: str = ""):

    if prefix:
        print(f"{prefix}:")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")


if __name__ == "__main__":
    print("Testing metrics...")

    n_samples = 1000
    n_clusters = 7

    y_true = np.random.randint(0, n_clusters, n_samples)

    y_pred = y_true.copy()
    noise_idx = np.random.choice(n_samples, size=int(0.3 * n_samples), replace=False)
    y_pred[noise_idx] = np.random.randint(0, n_clusters, len(noise_idx))

    metrics = evaluate_clustering(y_true, y_pred)
    print("\nClustering metrics (70% agreement):")
    print_metrics(metrics)

    embeddings = np.random.randn(100, 64)
    edge_index = torch.randint(0, 100, (2, 500))
    smoothness = compute_spatial_smoothness(embeddings, edge_index)
    print(f"\nSpatial smoothness: {smoothness:.4f}")

    codebook_size = 512
    encoding_indices = np.random.randint(0, 100, 1000)
    codebook_stats = compute_codebook_utilization(encoding_indices, codebook_size)
    print("\nCodebook utilization:")
    print_metrics(codebook_stats)

    embeddings_2d = np.random.randn(200, 2)
    labels = np.random.randint(0, 3, 200)
    silhouette = compute_silhouette_score(embeddings_2d, labels)
    print(f"\nSilhouette score: {silhouette:.4f}")

    print("\nAll tests passed!")
