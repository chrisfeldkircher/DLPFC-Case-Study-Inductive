import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
from typing import List, Tuple, Optional


class PairNorm(nn.Module):

    def __init__(self, scale=1.0, eps=1e-5):
        super().__init__()
        self.scale = scale
        self.eps = eps

    def forward(self, x):
        x = x - x.mean(dim=0, keepdim=True)
        std = x.pow(2).mean().sqrt() + self.eps
        return self.scale * x / std


def drop_edge(edge_index, edge_attr, drop_rate=0.1, training=True):

    if not training or drop_rate <= 0:
        return edge_index, edge_attr

    num_edges = edge_index.size(1)
    keep_mask = torch.rand(num_edges, device=edge_index.device) > drop_rate

    return edge_index[:, keep_mask], edge_attr[keep_mask]


class MultiscaleGAT(nn.Module):

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        num_heads: List[int],
        num_scales: int = 2,
        dropout: float = 0.2,
        fusion_method: str = "concat",
        use_pairnorm: bool = True,
        pairnorm_scale: float = 1.0,
        drop_edge_rate: float = 0.0,
        add_self_loops: bool = True,
    ):
        super().__init__()

        assert num_scales >= 1, "num_scales must be >= 1"
        assert fusion_method in [
            "concat",
            "gated",
        ], "fusion_method must be 'concat' or 'gated'"

        self.num_scales = num_scales
        self.fusion_method = fusion_method
        self.use_pairnorm = use_pairnorm
        self.drop_edge_rate = drop_edge_rate

        self.scale_gat_layers = nn.ModuleList()

        for scale_idx in range(num_scales):
            scale_layers = nn.ModuleList()
            gat_concat = [True] * (len(hidden_dims) - 1) + [False]

            in_dim = input_dim
            for i, (hidden_dim, heads, concat) in enumerate(
                zip(hidden_dims, num_heads, gat_concat)
            ):
                out_dim = hidden_dim * heads if concat else hidden_dim

                scale_layers.append(
                    GATv2Conv(
                        in_channels=in_dim,
                        out_channels=hidden_dim,
                        heads=heads,
                        concat=concat,
                        dropout=dropout,
                        edge_dim=1,
                        add_self_loops=add_self_loops,
                        bias=True,
                    )
                )
                in_dim = out_dim

            self.scale_gat_layers.append(scale_layers)

        if use_pairnorm:
            self.pair_norms = nn.ModuleList(
                [
                    nn.ModuleList(
                        [
                            PairNorm(scale=pairnorm_scale)
                            for _ in range(len(hidden_dims))
                        ]
                    )
                    for _ in range(num_scales)
                ]
            )

        self.dropout = nn.Dropout(dropout)
        self.activation = nn.ELU()

        final_dim_per_scale = hidden_dims[-1]

        if fusion_method == "concat":

            self.fusion = nn.Sequential(
                nn.Linear(final_dim_per_scale * num_scales, final_dim_per_scale),
                nn.ELU(),
                nn.Dropout(dropout),
            )
            self.output_dim = final_dim_per_scale

        elif fusion_method == "gated":

            self.gate = nn.Sequential(
                nn.Linear(final_dim_per_scale * num_scales, num_scales),
                nn.Softmax(dim=-1),
            )
            self.output_dim = final_dim_per_scale

    def forward(
        self,
        x: torch.Tensor,
        edge_indices: List[torch.Tensor],
        edge_attrs: List[torch.Tensor],
    ) -> torch.Tensor:

        assert (
            len(edge_indices) == self.num_scales
        ), f"Expected {self.num_scales} edge_indices, got {len(edge_indices)}"
        assert (
            len(edge_attrs) == self.num_scales
        ), f"Expected {self.num_scales} edge_attrs, got {len(edge_attrs)}"

        scale_embeddings = []

        for scale_idx in range(self.num_scales):
            h = x
            edge_index = edge_indices[scale_idx]
            edge_attr = edge_attrs[scale_idx]

            if edge_attr.dim() == 1:
                edge_attr = edge_attr.unsqueeze(-1)

            if self.training and self.drop_edge_rate > 0:
                edge_index, edge_attr = drop_edge(
                    edge_index, edge_attr, self.drop_edge_rate, training=True
                )

            gat_layers = self.scale_gat_layers[scale_idx]

            for layer_idx, gat_layer in enumerate(gat_layers):
                h = gat_layer(h, edge_index, edge_attr=edge_attr)
                h = self.activation(h)

                if self.use_pairnorm:
                    h = self.pair_norms[scale_idx][layer_idx](h)

                if layer_idx < len(gat_layers) - 1:
                    h = self.dropout(h)

            scale_embeddings.append(h)

        if self.fusion_method == "concat":

            h_concat = torch.cat(scale_embeddings, dim=-1)
            h_fused = self.fusion(h_concat)

        elif self.fusion_method == "gated":

            h_concat = torch.cat(scale_embeddings, dim=-1)
            gates = self.gate(h_concat)

            h_fused = torch.zeros_like(scale_embeddings[0])
            for scale_idx in range(self.num_scales):
                h_fused = (
                    h_fused
                    + gates[:, scale_idx : scale_idx + 1] * scale_embeddings[scale_idx]
                )

        return h_fused, scale_embeddings


def compute_scale_consistency_loss(
    scale_embeddings: List[torch.Tensor], temperature: float = 0.1
) -> torch.Tensor:

    if len(scale_embeddings) < 2:
        return torch.tensor(0.0, device=scale_embeddings[0].device)

    num_scales = len(scale_embeddings)

    normalized_embs = [F.normalize(emb, dim=-1) for emb in scale_embeddings]

    total_loss = 0.0
    num_pairs = 0

    for i in range(num_scales):
        for j in range(i + 1, num_scales):

            cos_sim = (normalized_embs[i] * normalized_embs[j]).sum(dim=-1)

            loss = (1.0 - cos_sim).mean()
            total_loss = total_loss + loss
            num_pairs += 1

    return total_loss / num_pairs if num_pairs > 0 else torch.tensor(0.0)


def create_multiscale_graphs(
    edge_index: torch.Tensor,
    edge_dist: torch.Tensor,
    num_nodes: int,
    num_scales: int = 2,
    heat_t_scales: Optional[List[float]] = None,
    method: str = "heat_bandwidth",
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:

    if heat_t_scales is None:

        heat_t_scales = [0.5 * (2**i) for i in range(num_scales)]

    edge_indices = []
    edge_attrs = []

    if method == "heat_bandwidth":

        mean_dist = edge_dist.mean()
        normalized_dist = edge_dist / (mean_dist + 1e-6)

        for t in heat_t_scales:

            edge_weight = torch.exp(-(normalized_dist**2) / (4 * t))

            q95 = torch.quantile(edge_weight, 0.95)
            edge_weight = torch.clamp(edge_weight, max=q95)

            edge_indices.append(edge_index.clone())
            edge_attrs.append(edge_weight)

    elif method == "knn_subgraph":

        for scale_idx in range(num_scales):
            if scale_idx == 0:

                edge_indices.append(edge_index.clone())
                edge_attrs.append(edge_dist.clone())
            else:

                keep_ratio = 0.5**scale_idx
                num_edges_to_keep = int(edge_index.size(1) * keep_ratio)

                _, top_indices = torch.topk(
                    -edge_dist,
                    k=min(num_edges_to_keep, edge_index.size(1)),
                    sorted=False,
                )

                edge_indices.append(edge_index[:, top_indices])
                edge_attrs.append(edge_dist[top_indices])

    else:
        raise ValueError(f"Unknown method: {method}")

    return edge_indices, edge_attrs


if __name__ == "__main__":
    print("Testing Multiscale GAT...")

    num_nodes = 100
    input_dim = 64
    num_edges = 500

    x = torch.randn(num_nodes, input_dim)

    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    edge_dist = torch.rand(num_edges) * 10

    num_scales = 3
    edge_indices, edge_attrs = create_multiscale_graphs(
        edge_index, edge_dist, num_nodes, num_scales=num_scales, method="heat_bandwidth"
    )

    print(f"Created {num_scales} scales:")
    for i, (ei, ea) in enumerate(zip(edge_indices, edge_attrs)):
        print(
            f"  Scale {i}: {ei.size(1)} edges, "
            f"weight range [{ea.min():.4f}, {ea.max():.4f}]"
        )

    model = MultiscaleGAT(
        input_dim=input_dim,
        hidden_dims=[64, 32, 32],
        num_heads=[4, 4, 4],
        num_scales=num_scales,
        fusion_method="concat",
    )

    print(f"\nMultiscaleGAT output dim: {model.output_dim}")

    h_fused, scale_embeddings = model(x, edge_indices, edge_attrs)

    print(f"\nOutput shapes:")
    print(f"  Fused embedding: {h_fused.shape}")
    for i, emb in enumerate(scale_embeddings):
        print(f"  Scale {i} embedding: {emb.shape}")

    sc_loss = compute_scale_consistency_loss(scale_embeddings)
    print(f"\nScale consistency loss: {sc_loss.item():.4f}")

    print("\nAll tests passed!")
