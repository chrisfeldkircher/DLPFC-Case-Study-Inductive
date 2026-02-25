import torch
from torch_geometric.data import Data
import numpy as np
from scipy import sparse
from typing import Optional

from .spectral_utils import heat_kernel_edge_weights_spectral


def adata_to_pyg_data(
    adata,
    use_heat_kernel: bool = True,
    heat_t: float = 1.0,
    knn: int = 8,
    heat_method: str = "spectral",
    undirected: bool = True,
) -> Data:

    if sparse.issparse(adata.X):
        x = torch.tensor(adata.X.toarray(), dtype=torch.float32)
    else:
        x = torch.tensor(adata.X, dtype=torch.float32)

    pos = torch.tensor(adata.obsm["spatial"], dtype=torch.float32)

    y = None
    if "Ground Truth" in adata.obs:
        labels = adata.obs["Ground Truth"].astype("category")
        y = torch.tensor(labels.cat.codes.values, dtype=torch.long)

    if use_heat_kernel:

        spatial_coords = adata.obsm["spatial"]
        edge_index, edge_dist = create_spatial_graph_knn(
            spatial_coords, k=knn, return_distances=True, undirected=undirected
        )

        if heat_method == "gaussian":

            mean_dist = edge_dist.mean()
            normalized_dist = edge_dist / (mean_dist + 1e-6)

            edge_attr = torch.exp(-(normalized_dist**2) / (4 * heat_t))
        elif heat_method == "spectral":

            edge_attr = heat_kernel_edge_weights_spectral(
                edge_index=edge_index,
                edge_distance=edge_dist,
                num_nodes=spatial_coords.shape[0],
                t=heat_t,
            )
        else:
            raise ValueError(f"Unknown heat_method: {heat_method}")
    else:

        adj = adata.obsp["spatial_connectivities"].tocoo()

        edge_index = torch.tensor(np.vstack([adj.row, adj.col]), dtype=torch.long)
        edge_attr = torch.ones(edge_index.size(1), dtype=torch.float32)

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        pos=pos,
        y=y,
        num_nodes=x.size(0),
    )

    return data


def create_spatial_graph_knn(
    spatial_coords: np.ndarray,
    k: int = 8,
    return_distances: bool = False,
    undirected: bool = True,
):

    from sklearn.neighbors import kneighbors_graph

    A = kneighbors_graph(spatial_coords, k, mode="distance", include_self=False)
    A = A.tocoo()

    if undirected:

        rows = np.concatenate([A.row, A.col])
        cols = np.concatenate([A.col, A.row])
        data = np.concatenate([A.data, A.data])

        order = np.lexsort((cols, rows))
        rows = rows[order]
        cols = cols[order]
        data = data[order]

        uniq_rows = [rows[0]]
        uniq_cols = [cols[0]]
        uniq_data = [data[0]]

        for r, c, d in zip(rows[1:], cols[1:], data[1:]):
            if r == uniq_rows[-1] and c == uniq_cols[-1]:
                if d < uniq_data[-1]:
                    uniq_data[-1] = d
            else:
                uniq_rows.append(r)
                uniq_cols.append(c)
                uniq_data.append(d)

        A = sparse.coo_matrix((uniq_data, (uniq_rows, uniq_cols)), shape=A.shape)

    edge_index = torch.tensor(np.vstack([A.row, A.col]), dtype=torch.long)

    if return_distances:
        edge_attr = torch.tensor(A.data, dtype=torch.float32)
        return edge_index, edge_attr
    else:
        return edge_index


def adata_to_pyg_data_extended(
    adata,
    use_heat_kernel: bool = True,
    heat_t: float = 1.0,
    knn: int = 8,
    heat_method: str = "gaussian",
    undirected: bool = True,
    use_extended_edges: bool = True,
) -> Data:

    from scipy import sparse

    if sparse.issparse(adata.X):
        x = torch.tensor(adata.X.toarray(), dtype=torch.float32)
    else:
        x = torch.tensor(adata.X, dtype=torch.float32)

    pos = torch.tensor(adata.obsm["spatial"], dtype=torch.float32)

    y = None
    if "Ground Truth" in adata.obs:
        labels = adata.obs["Ground Truth"].astype("category")
        y = torch.tensor(labels.cat.codes.values, dtype=torch.long)

    spatial_coords = adata.obsm["spatial"]
    edge_index, edge_dist = create_spatial_graph_knn(
        spatial_coords, k=knn, return_distances=True, undirected=undirected
    )

    if use_heat_kernel:
        if heat_method == "gaussian":
            mean_dist = edge_dist.mean()
            normalized_dist = edge_dist / (mean_dist + 1e-6)
            edge_weights = torch.exp(-(normalized_dist**2) / (4 * heat_t))
        elif heat_method == "spectral":
            edge_weights = heat_kernel_edge_weights_spectral(
                edge_index=edge_index,
                edge_distance=edge_dist,
                num_nodes=spatial_coords.shape[0],
                t=heat_t,
            )
        else:
            raise ValueError(f"Unknown heat_method: {heat_method}")
    else:
        edge_weights = torch.ones(edge_index.size(1), dtype=torch.float32)

    if use_extended_edges:
        from data.data import create_extended_edge_features

        edge_attr = create_extended_edge_features(edge_index, edge_weights, pos)
    else:
        edge_attr = (
            edge_weights.unsqueeze(-1) if edge_weights.dim() == 1 else edge_weights
        )

    barcodes = list(adata.obs_names)

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        pos=pos,
        y=y,
        num_nodes=x.size(0),
    )

    data.barcodes = barcodes

    return data


def batch_adata_to_pyg(
    adata_dict: dict,
    use_heat_kernel: bool = True,
    heat_t: float = 1.0,
    knn: int = 8,
    heat_method: str = "spectral",
    undirected: bool = True,
) -> dict:

    data_dict = {}

    for sample_id, adata in adata_dict.items():
        print(f"Converting {sample_id}...")
        data = adata_to_pyg_data(
            adata,
            use_heat_kernel=use_heat_kernel,
            heat_t=heat_t,
            knn=knn,
            heat_method=heat_method,
            undirected=undirected,
        )
        data_dict[sample_id] = data

    return data_dict


def get_label_mapping(adata):
    if "Ground Truth" not in adata.obs:
        return None

    labels = adata.obs["Ground Truth"].astype("category")
    label_map = dict(enumerate(labels.cat.categories))

    return label_map


def verify_img_feature_alignment(
    pyg_data, img_features_cache: dict, slide_id: str
) -> bool:
    if not hasattr(pyg_data, "barcodes"):
        raise ValueError(
            f"PyG data for {slide_id} missing 'barcodes' attribute. "
            "Use adata_to_pyg_data_extended() to preserve barcodes."
        )

    pyg_barcodes = pyg_data.barcodes
    img_barcodes = img_features_cache.get("barcodes", [])

    if len(pyg_barcodes) != len(img_barcodes):
        raise ValueError(
            f"Barcode count mismatch for {slide_id}: "
            f"PyG has {len(pyg_barcodes)}, image cache has {len(img_barcodes)}"
        )

    if list(pyg_barcodes) != list(img_barcodes):

        for i, (b1, b2) in enumerate(zip(pyg_barcodes, img_barcodes)):
            if b1 != b2:
                raise ValueError(
                    f"Barcode mismatch at index {i} for {slide_id}: "
                    f"PyG='{b1}', image='{b2}'"
                )

    return True


def verify_img_features_dict_alignment(
    pyg_data_dict: dict, img_features_dict: dict
) -> bool:

    print("\nVerifying image feature alignment...")
    for slide_id in pyg_data_dict:
        if slide_id not in img_features_dict:
            print(f"  WARNING: {slide_id} missing from img_features_dict")
            continue

        pyg_data = pyg_data_dict[slide_id]
        if not hasattr(pyg_data, "barcodes"):
            print(f"  WARNING: {slide_id} PyG data missing barcodes, skipping check")
            continue

        n_pyg = len(pyg_data.barcodes)
        img_feat = img_features_dict[slide_id]
        n_img = img_feat.shape[0] if hasattr(img_feat, "shape") else len(img_feat)

        if n_pyg != n_img:
            raise ValueError(
                f"Size mismatch for {slide_id}: PyG has {n_pyg} nodes, "
                f"img features has {n_img} rows"
            )

        print(f"  {slide_id}: {n_pyg} nodes aligned")

    print("  All slides aligned!")
    return True


def batch_adata_to_pyg_extended(
    adata_dict: dict,
    use_heat_kernel: bool = True,
    heat_t: float = 1.0,
    knn: int = 8,
    heat_method: str = "gaussian",
    undirected: bool = True,
    use_extended_edges: bool = True,
) -> dict:

    data_dict = {}

    for sample_id, adata in adata_dict.items():
        print(f"Converting {sample_id} (extended edges={use_extended_edges})...")
        data = adata_to_pyg_data_extended(
            adata,
            use_heat_kernel=use_heat_kernel,
            heat_t=heat_t,
            knn=knn,
            heat_method=heat_method,
            undirected=undirected,
            use_extended_edges=use_extended_edges,
        )
        data_dict[sample_id] = data

    return data_dict


if __name__ == "__main__":
    print("Testing graph utilities...")

    class MockAnnData:
        def __init__(self, n_spots=100, n_genes=3000):

            self.X = sparse.csr_matrix(np.random.randn(n_spots, n_genes))

            self.obsm = {"spatial": np.random.rand(n_spots, 2) * 100}

            import pandas as pd

            labels = pd.Categorical(
                np.random.choice(["Layer_1", "Layer_2", "Layer_3"], n_spots)
            )
            self.obs = pd.DataFrame({"Ground Truth": labels})

            from sklearn.metrics import pairwise_distances

            dists = pairwise_distances(self.obsm["spatial"])
            self.obsp = {
                "spatial_distances": sparse.csr_matrix(dists),
                "spatial_connectivities": sparse.csr_matrix(dists < 10),
            }

    adata = MockAnnData(n_spots=100, n_genes=3000)

    print(f"Mock AnnData: {adata.X.shape}")

    data = adata_to_pyg_data(adata, use_heat_kernel=False)
    print(f"\nWithout heat kernel:")
    print(f"  Nodes: {data.num_nodes}")
    print(f"  Edges: {data.edge_index.size(1)}")
    print(f"  Features: {data.x.shape}")
    print(f"  Labels: {data.y.shape if data.y is not None else None}")

    data_heat_gauss = adata_to_pyg_data(
        adata, use_heat_kernel=True, heat_t=1.0, knn=8, heat_method="gaussian"
    )
    print(f"\nWith Gaussian heat kernel:")
    print(f"  Nodes: {data_heat_gauss.num_nodes}")
    print(f"  Edges: {data_heat_gauss.edge_index.size(1)}")
    print(
        f"  Edge weights range: [{data_heat_gauss.edge_attr.min():.4f}, {data_heat_gauss.edge_attr.max():.4f}]"
    )

    edge_index, edge_dist = create_spatial_graph_knn(
        adata.obsm["spatial"], k=8, return_distances=True
    )
    print(f"\nDirect KNN graph:")
    print(f"  Edges: {edge_index.size(1)}")
    print(f"  Distance range: [{edge_dist.min():.4f}, {edge_dist.max():.4f}]")

    label_map = get_label_mapping(adata)
    print(f"\nLabel mapping: {label_map}")

    print("\nAll tests passed!")
