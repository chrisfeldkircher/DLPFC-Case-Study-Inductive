import torch
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh
from typing import Tuple, Optional


def compute_graph_laplacian(
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    num_nodes: int,
    normalized: bool = True,
) -> sparse.csr_matrix:

    row = edge_index[0].cpu().numpy()
    col = edge_index[1].cpu().numpy()
    data = edge_weight.cpu().numpy()

    W = sparse.coo_matrix((data, (row, col)), shape=(num_nodes, num_nodes))
    W = W.tocsr()

    W = (W + W.T) / 2

    degrees = np.array(W.sum(axis=1)).flatten()

    if normalized:

        D_inv_sqrt = sparse.diags(1.0 / np.sqrt(degrees + 1e-10))
        L = sparse.eye(num_nodes) - D_inv_sqrt @ W @ D_inv_sqrt
    else:

        D = sparse.diags(degrees)
        L = D - W

    return L.tocsr()


def compute_heat_kernel_spectral(
    L: sparse.csr_matrix, t: float = 1.0, num_eigenvectors: Optional[int] = None
) -> np.ndarray:

    num_nodes = L.shape[0]

    if num_eigenvectors is None:
        num_eigenvectors = min(100, num_nodes - 2)

    try:
        eigenvalues, eigenvectors = eigsh(
            L, k=num_eigenvectors, which="SM", maxiter=10000
        )
    except Exception as e:
        print(f"Warning: eigsh failed ({e}), using fewer eigenvectors")
        num_eigenvectors = min(50, num_nodes - 2)
        eigenvalues, eigenvectors = eigsh(L, k=num_eigenvectors, which="SM")

    heat_eigenvalues = np.exp(-t * eigenvalues)

    H_t = eigenvectors @ np.diag(heat_eigenvalues) @ eigenvectors.T

    return H_t


def heat_kernel_edge_weights_gaussian(
    edge_distance: torch.Tensor, t: float = 1.0
) -> torch.Tensor:

    heat_weights = torch.exp(-(edge_distance**2) / (4 * t))
    return heat_weights


def heat_kernel_edge_weights_spectral(
    edge_index: torch.Tensor,
    edge_distance: torch.Tensor,
    num_nodes: int,
    t: float = 1.0,
    num_eigenvectors: Optional[int] = None,
) -> torch.Tensor:

    mean_dist = torch.mean(edge_distance)
    normalized_dist = edge_distance / (mean_dist + 1e-6)
    edge_weight = torch.exp(-(normalized_dist**2) / (4 * t))

    L = compute_graph_laplacian(edge_index, edge_weight, num_nodes, normalized=True)

    H_t = compute_heat_kernel_spectral(L, t, num_eigenvectors)

    row = edge_index[0].cpu().numpy()
    col = edge_index[1].cpu().numpy()
    heat_weights_np = H_t[row, col].flatten()

    heat_weights = torch.tensor(heat_weights_np, dtype=torch.float32)

    return heat_weights


def get_heat_kernel_matrix(
    spatial_distances: sparse.csr_matrix,
    t: float = 1.0,
    knn: int = 8,
    method: str = "spectral",
) -> Tuple[torch.Tensor, torch.Tensor]:

    num_nodes = spatial_distances.shape[0]

    D = spatial_distances.tocoo()

    edges = []
    edge_dists = []

    for i in range(num_nodes):

        mask = D.row == i
        neighbors = D.col[mask]
        dists = D.data[mask]

        if len(neighbors) == 0:
            continue

        if len(neighbors) > knn:
            idx = np.argpartition(dists, knn)[:knn]
            neighbors = neighbors[idx]
            dists = dists[idx]

        for j, d in zip(neighbors, dists):
            edges.append([i, j])
            edge_dists.append(d)

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    edge_distance = torch.tensor(edge_dists, dtype=torch.float32)

    if method == "gaussian":
        heat_weights = heat_kernel_edge_weights_gaussian(edge_distance, t)
    elif method == "spectral":
        heat_weights = heat_kernel_edge_weights_spectral(
            edge_index, edge_distance, num_nodes, t
        )
    else:
        raise ValueError(f"Unknown method: {method}. Use 'spectral' or 'gaussian'.")

    return edge_index, heat_weights


def add_self_loops(
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    num_nodes: int,
    fill_value: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:

    self_loop_idx = torch.arange(num_nodes, dtype=torch.long)
    self_loop_edges = torch.stack([self_loop_idx, self_loop_idx], dim=0)

    self_loop_attr = torch.full((num_nodes,), fill_value, dtype=edge_attr.dtype)

    edge_index = torch.cat([edge_index, self_loop_edges], dim=1)
    edge_attr = torch.cat([edge_attr, self_loop_attr], dim=0)

    return edge_index, edge_attr


if __name__ == "__main__":
    print("Testing spectral utilities...")

    num_nodes = 20
    edges = []
    distances = []

    for i in range(num_nodes):
        j = (i + 1) % num_nodes
        edges.append([i, j])
        edges.append([j, i])
        distances.append(1.0)
        distances.append(1.0)

    edge_index = torch.tensor(edges, dtype=torch.long).t()
    edge_distance = torch.tensor(distances, dtype=torch.float32)

    print(f"Graph: {num_nodes} nodes, {edge_index.size(1)} edges")

    heat_weights_gauss = heat_kernel_edge_weights_gaussian(edge_distance, t=1.0)
    print(f"\nGaussian heat kernel:")
    print(
        f"  Weights range: [{heat_weights_gauss.min():.4f}, {heat_weights_gauss.max():.4f}]"
    )
    print(f"  Mean weight: {heat_weights_gauss.mean():.4f}")

    heat_weights_spectral = heat_kernel_edge_weights_spectral(
        edge_index, edge_distance, num_nodes, t=1.0, num_eigenvectors=15
    )
    print(f"\nSpectral heat kernel:")
    print(
        f"  Weights range: [{heat_weights_spectral.min():.4f}, {heat_weights_spectral.max():.4f}]"
    )
    print(f"  Mean weight: {heat_weights_spectral.mean():.4f}")

    from scipy.sparse import csr_matrix

    row = edge_index[0].numpy()
    col = edge_index[1].numpy()
    data = edge_distance.numpy()
    D_sparse = csr_matrix((data, (row, col)), shape=(num_nodes, num_nodes))

    edge_idx, heat_w = get_heat_kernel_matrix(D_sparse, t=1.0, knn=2, method="gaussian")
    print(f"\nKNN graph from sparse matrix:")
    print(f"  Edges: {edge_idx.size(1)}")
    print(f"  Heat weights range: [{heat_w.min():.4f}, {heat_w.max():.4f}]")

    print("\nAll tests passed!")
