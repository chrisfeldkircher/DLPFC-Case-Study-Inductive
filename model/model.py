import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch_geometric.nn import GATv2Conv
import numpy as np
from sklearn.cluster import KMeans

from .vqvae import VectorQuantizer, VQVAEEncoder, VQVAEDecoder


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


class VQVAE_GAT_HeatKernel(nn.Module):

    def __init__(
        self,
        n_genes: int = 3000,
        latent_dim: int = 64,
        codebook_size: int = 256,
        commitment_cost: float = 0.05,
        encoder_hidden_dims: list = [1024, 512],
        decoder_hidden_dims: list = [512, 1024],
        gat_hidden_dims: list = [64, 32, 32],
        gat_heads: list = [4, 4, 4],
        gat_concat: list | None = None,
        gat_dropout: float = 0.2,
        gat_add_self_loops: bool = True,
        gat_residual: bool = False,
        final_embedding_dim: int = 64,
        ema_decay: float = 0.9,
        dropout: float = 0.1,
        pairnorm_scale: float = 1.0,
    ):
        super().__init__()

        self.n_genes = n_genes
        self.latent_dim = latent_dim
        self.final_embedding_dim = final_embedding_dim
        self.gat_residual = gat_residual
        self._vqvae_frozen = False

        self.encoder = VQVAEEncoder(
            input_dim=n_genes,
            hidden_dims=encoder_hidden_dims,
            latent_dim=latent_dim,
            dropout=dropout,
        )

        self.quantizer = VectorQuantizer(
            num_embeddings=codebook_size,
            embedding_dim=latent_dim,
            commitment_cost=commitment_cost,
            decay=ema_decay,
        )

        self.decoder = VQVAEDecoder(
            latent_dim=latent_dim,
            hidden_dims=decoder_hidden_dims,
            output_dim=n_genes,
            dropout=dropout,
        )

        self.gat_layers = nn.ModuleList()

        if gat_concat is None:
            gat_concat = [True] * (len(gat_hidden_dims) - 1) + [False]

        if not (len(gat_hidden_dims) == len(gat_heads) == len(gat_concat)):
            raise ValueError(
                "gat_hidden_dims, gat_heads, and gat_concat must have the same length. "
                f"Got {len(gat_hidden_dims)}, {len(gat_heads)}, {len(gat_concat)}."
            )

        in_dim = latent_dim
        for i, (hidden_dim, heads, concat) in enumerate(
            zip(gat_hidden_dims, gat_heads, gat_concat)
        ):
            out_dim = hidden_dim * heads if concat else hidden_dim

            self.gat_layers.append(
                GATv2Conv(
                    in_channels=in_dim,
                    out_channels=hidden_dim,
                    heads=heads,
                    concat=concat,
                    dropout=gat_dropout,
                    edge_dim=1,
                    add_self_loops=gat_add_self_loops,
                    bias=True,
                )
            )
            in_dim = out_dim

        self.gat_dropout = nn.Dropout(gat_dropout)
        self.gat_activation = nn.ELU()
        self.drop_edge_rate = 0.0
        self.use_pairnorm = True

        self.pair_norms = nn.ModuleList(
            [PairNorm(scale=pairnorm_scale) for _ in range(len(gat_hidden_dims))]
        )

        if final_embedding_dim != in_dim:
            self.final_projection = nn.Linear(in_dim, final_embedding_dim)
        else:
            self.final_projection = nn.Identity()

        if final_embedding_dim != latent_dim:
            self.align_projection = nn.Linear(latent_dim, final_embedding_dim)
        else:
            self.align_projection = nn.Identity()

        self.n_clusters = None
        self.cluster_centers = None
        self.dec_alpha = 1.0

    def init_cluster_centers(self, embeddings, n_clusters, device="cpu"):

        self.n_clusters = n_clusters
        kmeans = KMeans(n_clusters=n_clusters, n_init=20, random_state=0)
        kmeans.fit(embeddings)
        centers = torch.tensor(kmeans.cluster_centers_, dtype=torch.float32)
        self.cluster_centers = nn.Parameter(centers.to(device))

    def compute_soft_assignments(self, embedding):

        if self.cluster_centers is None:
            raise RuntimeError(
                "Cluster centers not initialized. Call init_cluster_centers first."
            )

        diff = embedding.unsqueeze(1) - self.cluster_centers.unsqueeze(0)
        dist_sq = torch.sum(diff**2, dim=2)

        q = (1.0 + dist_sq / self.dec_alpha) ** (-(self.dec_alpha + 1.0) / 2.0)
        q = q / q.sum(dim=1, keepdim=True)

        return q

    def compute_target_distribution(self, q):

        f = q.sum(dim=0, keepdim=True)
        p = (q**2) / f
        p = p / p.sum(dim=1, keepdim=True)
        return p

    def compute_dec_loss(self, embedding):

        if self.cluster_centers is None:
            return torch.tensor(0.0, device=embedding.device)

        q = self.compute_soft_assignments(embedding)
        p = self.compute_target_distribution(q.detach())

        loss = F.kl_div(q.log(), p, reduction="batchmean")
        return loss

    def encode(self, x):

        return self.encoder(x)

    def quantize(self, z):

        return self.quantizer(z)

    def decode(self, z_q):

        return self.decoder(z_q)

    def gat_forward(self, z_q, edge_index, edge_attr, return_pre_projection=False):

        if edge_attr.dim() == 1:
            edge_attr = edge_attr.unsqueeze(-1)

        if self.training and self.drop_edge_rate > 0:
            edge_index_drop, edge_attr_drop = drop_edge(
                edge_index, edge_attr, self.drop_edge_rate, training=True
            )
        else:
            edge_index_drop, edge_attr_drop = edge_index, edge_attr

        h = z_q

        for i, gat_layer in enumerate(self.gat_layers):
            h = gat_layer(h, edge_index_drop, edge_attr=edge_attr_drop)
            h = self.gat_activation(h)

            if self.use_pairnorm:
                h = self.pair_norms[i](h)

            if i < len(self.gat_layers) - 1:
                h = self.gat_dropout(h)

        h_pre = h

        h = self.final_projection(h)

        if self.gat_residual:
            h = h + self.align_projection(z_q)

        if return_pre_projection:
            return h, h_pre
        return h

    def forward(self, x, edge_index, edge_attr):

        z = self.encode(x)

        z_q, vq_loss, perplexity, encoding_indices = self.quantize(z)

        x_recon = self.decode(z_q)

        embedding, h_gene = self.gat_forward(
            z_q, edge_index, edge_attr, return_pre_projection=True
        )

        return {
            "x_recon": x_recon,
            "z": z,
            "z_q": z_q,
            "vq_loss": vq_loss,
            "perplexity": perplexity,
            "encoding_indices": encoding_indices,
            "embedding": embedding,
            "h_gene": h_gene,
        }

    def get_embedding(self, x, edge_index, edge_attr):

        with torch.no_grad():
            output = self.forward(x, edge_index, edge_attr)
            return output["embedding"]

    def freeze_vqvae(self):

        self._vqvae_frozen = True
        for param in self.encoder.parameters():
            param.requires_grad = False
        for param in self.quantizer.parameters():
            param.requires_grad = False
        for param in self.decoder.parameters():
            param.requires_grad = False
        self.encoder.eval()
        self.quantizer.eval()
        self.decoder.eval()
        self.quantizer.update_ema = False

    def freeze_gat(self):

        for param in self.gat_layers.parameters():
            param.requires_grad = False
        for param in self.final_projection.parameters():
            param.requires_grad = False

    def unfreeze_all(self):

        self._vqvae_frozen = False
        for param in self.parameters():
            param.requires_grad = True
        self.quantizer.update_ema = True

    def compute_loss(
        self,
        output,
        x_true,
        edge_index,
        edge_weights,
        lambda_recon=1.0,
        lambda_vq=1.0,
        lambda_spatial=0.1,
        lambda_align=0.0,
        lambda_var=0.0,
        target_var=1e-2,
        lambda_contrast=0.0,
        contrast_num_neg=5,
        contrast_temperature=0.2,
        lambda_dec=0.0,
        adaptive_spatial=False,
        spatial_threshold=0.5,
        per_node_normalize=False,
    ):

        recon_loss = nn.MSELoss()(output["x_recon"], x_true)

        vq_loss = output["vq_loss"]

        if lambda_spatial > 0:
            spatial_loss = self.compute_spatial_loss(
                output["embedding"],
                edge_index,
                edge_weights,
                adaptive=adaptive_spatial,
                threshold=spatial_threshold,
                per_node_normalize=per_node_normalize,
            )
        else:
            spatial_loss = torch.tensor(0.0, device=x_true.device)

        if lambda_align > 0:
            align_loss = self.compute_alignment_loss(output["embedding"], output["z_q"])
        else:
            align_loss = torch.tensor(0.0, device=x_true.device)

        if lambda_var > 0:
            var_loss = self.compute_variance_loss(output["embedding"], target_var)
        else:
            var_loss = torch.tensor(0.0, device=x_true.device)

        if lambda_contrast > 0:
            contrast_loss = self.compute_contrastive_loss(
                output["embedding"],
                edge_index,
                num_neg=contrast_num_neg,
                temperature=contrast_temperature,
            )
        else:
            contrast_loss = torch.tensor(0.0, device=x_true.device)

        if lambda_dec > 0 and self.cluster_centers is not None:
            dec_loss = self.compute_dec_loss(output["embedding"])
        else:
            dec_loss = torch.tensor(0.0, device=x_true.device)

        loss_terms = []
        if lambda_recon > 0:
            loss_terms.append(lambda_recon * recon_loss)
        if lambda_vq > 0:
            loss_terms.append(lambda_vq * vq_loss)
        if lambda_spatial > 0:
            loss_terms.append(lambda_spatial * spatial_loss)
        if lambda_align > 0:
            loss_terms.append(lambda_align * align_loss)
        if lambda_var > 0:
            loss_terms.append(lambda_var * var_loss)
        if lambda_contrast > 0:
            loss_terms.append(lambda_contrast * contrast_loss)
        if lambda_dec > 0 and self.cluster_centers is not None:
            loss_terms.append(lambda_dec * dec_loss)

        total_loss = (
            sum(loss_terms)
            if loss_terms
            else torch.tensor(0.0, device=x_true.device, requires_grad=True)
        )

        metrics = {
            "recon": recon_loss.item(),
            "vq": vq_loss.item(),
            "spatial": (
                spatial_loss.item() if isinstance(spatial_loss, torch.Tensor) else 0.0
            ),
            "total": total_loss.item(),
            "perplexity": output["perplexity"].item(),
            "align": align_loss.item() if isinstance(align_loss, torch.Tensor) else 0.0,
            "var": var_loss.item() if isinstance(var_loss, torch.Tensor) else 0.0,
            "contrast": (
                contrast_loss.item() if isinstance(contrast_loss, torch.Tensor) else 0.0
            ),
            "dec": dec_loss.item() if isinstance(dec_loss, torch.Tensor) else 0.0,
        }

        return total_loss, metrics

    def compute_spatial_loss(
        self,
        embedding,
        edge_index,
        edge_weights,
        adaptive=False,
        threshold=0.5,
        per_node_normalize=False,
    ):

        if edge_weights.dim() > 1:
            edge_weights = edge_weights.squeeze(-1)
        src, dst = edge_index[0], edge_index[1]
        dist2 = torch.sum((embedding[src] - embedding[dst]) ** 2, dim=1)

        if adaptive:

            emb_norm = F.normalize(embedding, dim=1)
            cos_sim = (emb_norm[src] * emb_norm[dst]).sum(dim=1)

            adaptive_weight = torch.sigmoid((cos_sim - threshold) * 5.0)
            combined_weights = edge_weights * adaptive_weight
        else:
            combined_weights = edge_weights

        if per_node_normalize:

            num_nodes = embedding.size(0)
            weighted_dist = combined_weights * dist2

            node_loss = torch.zeros(num_nodes, device=embedding.device)
            node_weight_sum = torch.zeros(num_nodes, device=embedding.device)
            node_loss.scatter_add_(0, src, weighted_dist)
            node_weight_sum.scatter_add_(0, src, combined_weights)

            valid_nodes = node_weight_sum > 1e-8
            if valid_nodes.sum() > 0:
                per_node_avg = node_loss[valid_nodes] / node_weight_sum[valid_nodes]
                return per_node_avg.mean()
            else:
                return torch.tensor(0.0, device=embedding.device)
        else:

            weight_sum = torch.sum(combined_weights) + 1e-8
            return torch.sum(combined_weights * dist2) / weight_sum

    def compute_alignment_loss(self, embedding, z_q):

        target = self.align_projection(z_q.detach())
        return nn.MSELoss()(embedding, target)

    def compute_variance_loss(self, embedding, target_var=1e-2):

        var = embedding.var(dim=0, unbiased=False).mean()
        return torch.relu(target_var - var)

    def compute_contrastive_loss(
        self, embedding, edge_index, num_neg=5, temperature=0.2
    ):

        if edge_index.numel() == 0:
            return torch.tensor(0.0, device=embedding.device)

        emb = F.normalize(embedding, dim=1)
        src, dst = edge_index[0], edge_index[1]
        pos_sim = (emb[src] * emb[dst]).sum(dim=1) / temperature

        num_nodes = emb.size(0)
        neg_idx = torch.randint(
            0, num_nodes, (src.size(0), num_neg), device=embedding.device
        )
        src_emb = emb[src].unsqueeze(1)
        neg_emb = emb[neg_idx]
        neg_sim = (src_emb * neg_emb).sum(dim=2) / temperature

        logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
        labels = torch.zeros(src.size(0), dtype=torch.long, device=embedding.device)
        return F.cross_entropy(logits, labels)

    def train_epoch(
        self,
        data,
        optimizer,
        lambda_recon=1.0,
        lambda_vq=1.0,
        lambda_spatial=0.1,
        lambda_align=0.0,
        lambda_var=0.0,
        target_var=1e-2,
        lambda_contrast=0.0,
        contrast_num_neg=5,
        contrast_temperature=0.2,
        lambda_dec=0.0,
        adaptive_spatial=False,
        spatial_threshold=0.5,
        per_node_normalize=False,
        grad_clip=1.0,
        device="cpu",
    ):

        self.train()
        if self._vqvae_frozen:

            self.encoder.eval()
            self.quantizer.eval()
            self.decoder.eval()
            self.quantizer.update_ema = False
        optimizer.zero_grad()

        x = data.x.to(device)
        edge_index = data.edge_index.to(device)
        edge_attr = data.edge_attr.to(device)

        output = self(x, edge_index, edge_attr)

        loss, metrics = self.compute_loss(
            output,
            x,
            edge_index,
            edge_attr,
            lambda_recon,
            lambda_vq,
            lambda_spatial,
            lambda_align,
            lambda_var,
            target_var,
            lambda_contrast,
            contrast_num_neg,
            contrast_temperature,
            lambda_dec,
            adaptive_spatial,
            spatial_threshold,
            per_node_normalize,
        )

        loss.backward()

        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=grad_clip)
        optimizer.step()

        return metrics

    @torch.no_grad()
    def evaluate(self, data, n_clusters=7, device="cpu"):

        was_training = self.training
        vqvae_frozen = self._vqvae_frozen
        self.eval()

        try:
            x = data.x.to(device)
            edge_index = data.edge_index.to(device)
            edge_attr = data.edge_attr.to(device)

            embedding = self.get_embedding(x, edge_index, edge_attr)
            embedding_np = embedding.cpu().numpy()

            kmeans = KMeans(n_clusters=n_clusters, random_state=0, n_init=20)
            y_pred = kmeans.fit_predict(embedding_np)

            metrics = {}
            if data.y is not None:
                from sklearn.metrics import (
                    adjusted_rand_score,
                    normalized_mutual_info_score,
                )
                from scipy.optimize import linear_sum_assignment

                y_true = data.y.cpu().numpy()

                metrics["ARI"] = adjusted_rand_score(y_true, y_pred)
                metrics["NMI"] = normalized_mutual_info_score(y_true, y_pred)

                D = max(y_pred.max(), y_true.max()) + 1
                w = np.zeros((D, D), dtype=np.int64)
                for i in range(y_pred.size):
                    w[y_pred[i], y_true[i]] += 1
                row_ind, col_ind = linear_sum_assignment(w.max() - w)
                metrics["ACC"] = w[row_ind, col_ind].sum() / y_pred.size

            return metrics, y_pred, embedding_np
        finally:
            if was_training:
                self.train()
                if vqvae_frozen:
                    self.encoder.eval()
                    self.quantizer.eval()
                    self.decoder.eval()
                    self.quantizer.update_ema = False

    def fit(
        self,
        data,
        val_data=None,
        monitor_data=None,
        stage1_epochs=200,
        stage2_epochs=300,
        stage3_epochs=100,
        stage1_lr=1e-3,
        stage2_lr=1e-3,
        stage3_lr=1e-4,
        lambda_recon=1.0,
        lambda_vq=1.0,
        lambda_spatial=0.1,
        lambda_align=0.0,
        lambda_var=0.0,
        target_var=1e-2,
        lambda_contrast=0.0,
        contrast_num_neg=5,
        contrast_temperature=0.2,
        lambda_dec=0.0,
        lambda_cluster=0.5,
        stage2_lambda_spatial=0.1,
        stage2_lambda_align=0.0,
        stage2_lambda_var=0.0,
        stage2_target_var=1e-2,
        stage2_lambda_contrast=0.0,
        stage2_contrast_num_neg=5,
        stage2_contrast_temperature=0.2,
        stage2_lambda_dec=0.0,
        stage2_precompute=True,
        stage2_adaptive_spatial=True,
        stage2_spatial_threshold=0.3,
        adaptive_spatial=False,
        spatial_threshold=0.5,
        grad_clip=1.0,
        stage3_early_stopping_patience=30,
        weight_decay=1e-4,
        device="cpu",
        print_every=20,
        n_clusters=7,
        early_stopping_patience=30,
        stage1_early_stopping_patience=None,
    ):

        self.to(device)

        if isinstance(data, dict):
            data_dict = data
            data_list = list(data_dict.values())
            multi_slide = True
        else:
            data_dict = {"single": data}
            data_list = [data]
            multi_slide = False

        if val_data is not None:
            if isinstance(val_data, dict):
                val_data_list = list(val_data.values())
            else:
                val_data_list = [val_data]
            use_validation = True
        else:
            val_data_list = None
            use_validation = False

        if monitor_data is not None:
            if isinstance(monitor_data, dict):
                monitor_data_list = list(monitor_data.values())
            else:
                monitor_data_list = [monitor_data]
            use_monitor = True
        else:
            monitor_data_list = None
            use_monitor = False

        history = {
            "total_loss": [],
            "recon_loss": [],
            "vq_loss": [],
            "spatial_loss": [],
            "align_loss": [],
            "var_loss": [],
            "contrast_loss": [],
            "cluster_loss": [],
            "dec_loss": [],
            "perplexity": [],
            "ari": [],
            "nmi": [],
            "acc": [],
            "val_total_loss": [],
            "val_ari": [],
            "val_nmi": [],
            "val_acc": [],
            "monitor_ari": [],
            "monitor_nmi": [],
            "monitor_acc": [],
        }

        stage1_patience = (
            early_stopping_patience
            if stage1_early_stopping_patience is None
            else stage1_early_stopping_patience
        )

        _missing_label = object()

        def _strip_labels(*data_lists):
            stripped = []
            seen = set()
            for data_list in data_lists:
                if data_list is None:
                    continue
                for data_obj in data_list:
                    obj_id = id(data_obj)
                    if obj_id in seen:
                        continue
                    seen.add(obj_id)
                    if hasattr(data_obj, "y"):
                        stripped.append((data_obj, data_obj.y))
                        data_obj.y = None
                    else:
                        stripped.append((data_obj, _missing_label))
            return stripped

        def _restore_labels(stripped):
            for data_obj, y_val in stripped:
                if y_val is _missing_label:
                    continue
                data_obj.y = y_val

        def _restore_training_state(was_training):
            if was_training:
                self.train()
                if self._vqvae_frozen:
                    self.encoder.eval()
                    self.quantizer.eval()
                    self.decoder.eval()
                    self.quantizer.update_ema = False

        @torch.no_grad()
        def _compute_stage1_val_loss(data_list):
            if not data_list:
                return None
            was_training = self.training
            self.eval()
            recon_losses = []
            vq_losses = []
            total_losses = []
            for data_obj in data_list:
                x = data_obj.x.to(device)
                z = self.encode(x)
                z_q, vq_loss, _, _ = self.quantize(z)
                x_recon = self.decode(z_q)
                recon_loss = F.mse_loss(x_recon, x)
                total_loss = lambda_recon * recon_loss + lambda_vq * vq_loss
                recon_losses.append(recon_loss.item())
                vq_losses.append(vq_loss.item())
                total_losses.append(total_loss.item())
            _restore_training_state(was_training)
            return {
                "recon": float(np.mean(recon_losses)),
                "vq": float(np.mean(vq_losses)),
                "total": float(np.mean(total_losses)),
            }

        @torch.no_grad()
        def _compute_stage2_val_loss(data_list):
            if not data_list:
                return None
            was_training = self.training
            self.eval()
            spatial_losses = []
            align_losses = []
            var_losses = []
            contrast_losses = []
            dec_losses = []
            total_losses = []
            for data_obj in data_list:
                x = data_obj.x.to(device)
                edge_index = data_obj.edge_index.to(device)
                edge_attr = data_obj.edge_attr.to(device)
                z = self.encode(x)
                z_q, _, _, _ = self.quantize(z)
                embedding = self.gat_forward(z_q, edge_index, edge_attr)

                spatial_loss = (
                    self.compute_spatial_loss(
                        embedding,
                        edge_index,
                        edge_attr,
                        adaptive=stage2_adaptive_spatial,
                        threshold=stage2_spatial_threshold,
                    )
                    if stage2_lambda_spatial > 0
                    else torch.tensor(0.0, device=embedding.device)
                )
                align_loss = (
                    self.compute_alignment_loss(embedding, z_q)
                    if stage2_lambda_align > 0
                    else torch.tensor(0.0, device=embedding.device)
                )
                var_loss = (
                    self.compute_variance_loss(embedding, stage2_target_var)
                    if stage2_lambda_var > 0
                    else torch.tensor(0.0, device=embedding.device)
                )
                contrast_loss = (
                    self.compute_contrastive_loss(
                        embedding,
                        edge_index,
                        num_neg=stage2_contrast_num_neg,
                        temperature=stage2_contrast_temperature,
                    )
                    if stage2_lambda_contrast > 0
                    else torch.tensor(0.0, device=embedding.device)
                )
                dec_loss = (
                    self.compute_dec_loss(embedding)
                    if stage2_lambda_dec > 0 and self.cluster_centers is not None
                    else torch.tensor(0.0, device=embedding.device)
                )

                total_loss = (
                    stage2_lambda_spatial * spatial_loss
                    + stage2_lambda_align * align_loss
                    + stage2_lambda_var * var_loss
                    + stage2_lambda_contrast * contrast_loss
                    + stage2_lambda_dec * dec_loss
                )

                spatial_losses.append(spatial_loss.item())
                align_losses.append(align_loss.item())
                var_losses.append(var_loss.item())
                contrast_losses.append(contrast_loss.item())
                dec_losses.append(dec_loss.item())
                total_losses.append(total_loss.item())
            _restore_training_state(was_training)
            return {
                "spatial": float(np.mean(spatial_losses)),
                "align": float(np.mean(align_losses)),
                "var": float(np.mean(var_losses)),
                "contrast": float(np.mean(contrast_losses)),
                "dec": float(np.mean(dec_losses)),
                "total": float(np.mean(total_losses)),
            }

        @torch.no_grad()
        def _compute_stage3_val_loss(data_list):
            if not data_list:
                return None
            was_training = self.training
            self.eval()
            metrics_list = []
            for data_obj in data_list:
                x = data_obj.x.to(device)
                edge_index = data_obj.edge_index.to(device)
                edge_attr = data_obj.edge_attr.to(device)
                output = self(x, edge_index, edge_attr)
                _, metrics = self.compute_loss(
                    output,
                    x,
                    edge_index,
                    edge_attr,
                    lambda_recon=lambda_recon,
                    lambda_vq=lambda_vq,
                    lambda_spatial=lambda_spatial,
                    lambda_align=lambda_align,
                    lambda_var=lambda_var,
                    target_var=target_var,
                    lambda_contrast=lambda_contrast,
                    contrast_num_neg=contrast_num_neg,
                    contrast_temperature=contrast_temperature,
                    lambda_dec=lambda_dec,
                    adaptive_spatial=adaptive_spatial,
                    spatial_threshold=spatial_threshold,
                )
                metrics_list.append(metrics)
            _restore_training_state(was_training)
            return {
                "total": float(np.mean([m["total"] for m in metrics_list])),
                "recon": float(np.mean([m["recon"] for m in metrics_list])),
                "vq": float(np.mean([m["vq"] for m in metrics_list])),
                "spatial": float(np.mean([m["spatial"] for m in metrics_list])),
                "align": float(np.mean([m["align"] for m in metrics_list])),
                "var": float(np.mean([m["var"] for m in metrics_list])),
                "contrast": float(np.mean([m["contrast"] for m in metrics_list])),
                "dec": float(np.mean([m["dec"] for m in metrics_list])),
                "perplexity": float(np.mean([m["perplexity"] for m in metrics_list])),
            }

        stripped_labels = _strip_labels(data_list, val_data_list)

        print("=" * 60)
        print(f"Stage 1: VQ-VAE Pre-training ({len(data_list)} slide(s))")
        print("=" * 60)

        self.freeze_gat()
        optimizer1 = optim.AdamW(
            filter(lambda p: p.requires_grad, self.parameters()),
            lr=stage1_lr,
            weight_decay=weight_decay,
        )
        scheduler1 = CosineAnnealingLR(optimizer1, T_max=stage1_epochs)

        best_stage1_loss = float("inf")
        best_stage1_state = None
        stage1_patience_counter = 0

        for epoch in range(stage1_epochs):

            epoch_metrics = []
            for data_obj in data_list:
                metrics = self.train_epoch(
                    data_obj,
                    optimizer1,
                    lambda_recon=lambda_recon,
                    lambda_vq=lambda_vq,
                    lambda_spatial=0.0,
                    grad_clip=grad_clip,
                    device=device,
                )
                epoch_metrics.append(metrics)

            scheduler1.step()

            avg_recon = np.mean([m["recon"] for m in epoch_metrics])
            avg_vq = np.mean([m["vq"] for m in epoch_metrics])
            avg_perplexity = np.mean([m["perplexity"] for m in epoch_metrics])
            avg_total = lambda_recon * avg_recon + lambda_vq * avg_vq

            val_stage1_loss = None
            stage1_improved = False
            if use_validation:
                val_metrics = _compute_stage1_val_loss(val_data_list)
                if val_metrics is not None:
                    val_stage1_loss = val_metrics["total"]
                    if val_stage1_loss < best_stage1_loss - 1e-6:
                        best_stage1_loss = val_stage1_loss
                        stage1_patience_counter = 0
                        best_stage1_state = {
                            k: v.detach().cpu().clone()
                            for k, v in self.state_dict().items()
                        }
                        stage1_improved = True
                    else:
                        stage1_patience_counter += 1

            history["recon_loss"].append(avg_recon)
            history["vq_loss"].append(avg_vq)
            history["perplexity"].append(avg_perplexity)
            history["spatial_loss"].append(0.0)
            history["align_loss"].append(0.0)
            history["var_loss"].append(0.0)
            history["contrast_loss"].append(0.0)
            history["cluster_loss"].append(0.0)
            history["dec_loss"].append(0.0)
            history["total_loss"].append(avg_total)
            history["val_total_loss"].append(
                val_stage1_loss if val_stage1_loss is not None else 0.0
            )
            history["ari"].append(0.0)
            history["nmi"].append(0.0)
            history["acc"].append(0.0)
            history["monitor_ari"].append(0.0)
            history["monitor_nmi"].append(0.0)
            history["monitor_acc"].append(0.0)

            if (epoch + 1) % print_every == 0:
                if val_stage1_loss is not None:
                    print(
                        f"Epoch {epoch+1:3d}/{stage1_epochs} - "
                        f"Recon: {avg_recon:.4f}, "
                        f"VQ: {avg_vq:.4f}, "
                        f"Val Loss: {val_stage1_loss:.4f}, "
                        f"Perplexity: {avg_perplexity:.2f}"
                    )
                    if stage1_improved:
                        print(f"  → New best Val Loss: {best_stage1_loss:.4f}")
                else:
                    print(
                        f"Epoch {epoch+1:3d}/{stage1_epochs} - "
                        f"Recon: {avg_recon:.4f}, "
                        f"VQ: {avg_vq:.4f}, "
                        f"Perplexity: {avg_perplexity:.2f}"
                    )

            if use_validation and stage1_patience > 0 and val_stage1_loss is not None:
                if stage1_patience_counter >= stage1_patience:
                    print(f"\nEarly stopping Stage 1 at epoch {epoch+1}")
                    print(f"Best Stage 1 val loss: {best_stage1_loss:.4f}")
                    break

        if best_stage1_state is not None:
            self.load_state_dict(best_stage1_state)

        self.unfreeze_all()
        print("Stage 1 complete!\n")

        if stage2_lambda_dec > 0 or lambda_dec > 0:
            print("Initializing DEC cluster centers...")
            all_embeddings = []
            with torch.no_grad():
                for data_obj in data_list:
                    x = data_obj.x.to(device)
                    edge_index = data_obj.edge_index.to(device)
                    edge_attr = data_obj.edge_attr.to(device)
                    output = self(x, edge_index, edge_attr)
                    all_embeddings.append(output["embedding"].cpu().numpy())
            all_embeddings = np.concatenate(all_embeddings, axis=0)
            self.init_cluster_centers(all_embeddings, n_clusters, device)
            print(
                f"  Initialized {n_clusters} cluster centers from {all_embeddings.shape[0]} samples\n"
            )

        def _average_metrics(data_list):
            metrics_list = []
            for data_obj in data_list:
                if data_obj.y is None:
                    continue
                metrics_eval, _, _ = self.evaluate(data_obj, n_clusters, device)
                metrics_list.append(metrics_eval)

            if not metrics_list:
                return None

            return {
                "ARI": np.mean([m.get("ARI", 0.0) for m in metrics_list]),
                "NMI": np.mean([m.get("NMI", 0.0) for m in metrics_list]),
                "ACC": np.mean([m.get("ACC", 0.0) for m in metrics_list]),
            }

        print("=" * 60)
        print(f"Stage 2: GAT Training ({len(data_list)} slide(s))")
        print("=" * 60)

        self.freeze_vqvae()
        optimizer2 = optim.AdamW(
            filter(lambda p: p.requires_grad, self.parameters()),
            lr=stage2_lr,
            weight_decay=weight_decay,
        )
        scheduler2 = ReduceLROnPlateau(
            optimizer2, mode="min", patience=20, factor=0.5, verbose=False
        )

        stage2_cache = None
        if stage2_precompute:
            stage2_cache = []
            with torch.no_grad():
                for data_obj in data_list:
                    x = data_obj.x.to(device)
                    edge_index = data_obj.edge_index.to(device)
                    edge_attr = data_obj.edge_attr.to(device)
                    z = self.encode(x)
                    z_q, _, _, _ = self.quantize(z)
                    stage2_cache.append(
                        {
                            "z_q": z_q.detach(),
                            "edge_index": edge_index,
                            "edge_attr": edge_attr,
                        }
                    )

        best_stage2_loss = float("inf")
        patience_counter = 0
        best_state = None

        for epoch in range(stage2_epochs):
            self.train()
            if self._vqvae_frozen:
                self.encoder.eval()
                self.quantizer.eval()
                self.decoder.eval()
                self.quantizer.update_ema = False

            epoch_metrics = []
            for idx, data_obj in enumerate(data_list):
                if stage2_cache is not None:
                    optimizer2.zero_grad()
                    cached = stage2_cache[idx]
                    embedding = self.gat_forward(
                        cached["z_q"], cached["edge_index"], cached["edge_attr"]
                    )

                    spatial_loss = (
                        self.compute_spatial_loss(
                            embedding,
                            cached["edge_index"],
                            cached["edge_attr"],
                            adaptive=stage2_adaptive_spatial,
                            threshold=stage2_spatial_threshold,
                        )
                        if stage2_lambda_spatial > 0
                        else torch.tensor(0.0, device=embedding.device)
                    )
                    align_loss = (
                        self.compute_alignment_loss(embedding, cached["z_q"])
                        if stage2_lambda_align > 0
                        else torch.tensor(0.0, device=embedding.device)
                    )
                    var_loss = (
                        self.compute_variance_loss(embedding, stage2_target_var)
                        if stage2_lambda_var > 0
                        else torch.tensor(0.0, device=embedding.device)
                    )
                    contrast_loss = (
                        self.compute_contrastive_loss(
                            embedding,
                            cached["edge_index"],
                            num_neg=stage2_contrast_num_neg,
                            temperature=stage2_contrast_temperature,
                        )
                        if stage2_lambda_contrast > 0
                        else torch.tensor(0.0, device=embedding.device)
                    )
                    dec_loss = (
                        self.compute_dec_loss(embedding)
                        if stage2_lambda_dec > 0 and self.cluster_centers is not None
                        else torch.tensor(0.0, device=embedding.device)
                    )

                    loss = (
                        stage2_lambda_spatial * spatial_loss
                        + stage2_lambda_align * align_loss
                        + stage2_lambda_var * var_loss
                        + stage2_lambda_contrast * contrast_loss
                        + stage2_lambda_dec * dec_loss
                    )
                    loss.backward()

                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.parameters(), max_norm=grad_clip
                        )
                    optimizer2.step()
                    epoch_metrics.append(
                        {
                            "spatial": spatial_loss.item(),
                            "align": align_loss.item(),
                            "var": var_loss.item(),
                            "contrast": contrast_loss.item(),
                            "dec": dec_loss.item(),
                        }
                    )
                else:
                    metrics = self.train_epoch(
                        data_obj,
                        optimizer2,
                        lambda_recon=0.0,
                        lambda_vq=0.0,
                        lambda_spatial=stage2_lambda_spatial,
                        lambda_align=stage2_lambda_align,
                        lambda_var=stage2_lambda_var,
                        target_var=stage2_target_var,
                        lambda_contrast=stage2_lambda_contrast,
                        contrast_num_neg=stage2_contrast_num_neg,
                        contrast_temperature=stage2_contrast_temperature,
                        lambda_dec=stage2_lambda_dec,
                        adaptive_spatial=stage2_adaptive_spatial,
                        spatial_threshold=stage2_spatial_threshold,
                        device=device,
                    )
                    epoch_metrics.append(metrics)

            avg_spatial = np.mean([m["spatial"] for m in epoch_metrics])
            avg_align = np.mean([m.get("align", 0.0) for m in epoch_metrics])
            avg_var = np.mean([m.get("var", 0.0) for m in epoch_metrics])
            avg_contrast = np.mean([m.get("contrast", 0.0) for m in epoch_metrics])
            avg_dec = np.mean([m.get("dec", 0.0) for m in epoch_metrics])

            avg_stage2_total = (
                stage2_lambda_spatial * avg_spatial
                + stage2_lambda_align * avg_align
                + stage2_lambda_var * avg_var
                + stage2_lambda_contrast * avg_contrast
                + stage2_lambda_dec * avg_dec
            )
            train_ari = 0.0
            train_nmi = 0.0
            train_acc = 0.0

            val_stage2_loss = None
            if use_validation:
                val_metrics = _compute_stage2_val_loss(val_data_list)
                if val_metrics is not None:
                    val_stage2_loss = val_metrics["total"]

            stage2_improved = False
            if val_stage2_loss is not None:
                scheduler2.step(val_stage2_loss)
                if val_stage2_loss < best_stage2_loss - 1e-6:
                    best_stage2_loss = val_stage2_loss
                    patience_counter = 0
                    best_state = {
                        k: v.detach().cpu().clone()
                        for k, v in self.state_dict().items()
                    }
                    stage2_improved = True
                else:
                    patience_counter += 1
            else:
                scheduler2.step(avg_stage2_total)
                if avg_stage2_total < best_stage2_loss - 1e-6:
                    best_stage2_loss = avg_stage2_total
                    patience_counter = 0
                    best_state = {
                        k: v.detach().cpu().clone()
                        for k, v in self.state_dict().items()
                    }
                    stage2_improved = True
                else:
                    patience_counter += 1

            val_ari, val_nmi, val_acc = 0.0, 0.0, 0.0

            if use_monitor:
                monitor_metrics = _average_metrics(monitor_data_list)
                if monitor_metrics is not None:
                    monitor_ari = monitor_metrics.get("ARI", 0.0)
                    monitor_nmi = monitor_metrics.get("NMI", 0.0)
                    monitor_acc = monitor_metrics.get("ACC", 0.0)
                else:
                    monitor_ari, monitor_nmi, monitor_acc = 0.0, 0.0, 0.0
            else:
                monitor_ari, monitor_nmi, monitor_acc = 0.0, 0.0, 0.0

            history["recon_loss"].append(0.0)
            history["vq_loss"].append(0.0)
            history["spatial_loss"].append(avg_spatial)
            history["align_loss"].append(avg_align)
            history["var_loss"].append(avg_var)
            history["contrast_loss"].append(avg_contrast)
            history["cluster_loss"].append(0.0)
            history["dec_loss"].append(avg_dec)
            history["perplexity"].append(0.0)
            history["total_loss"].append(avg_stage2_total)
            history["val_total_loss"].append(
                val_stage2_loss if val_stage2_loss is not None else 0.0
            )
            history["ari"].append(train_ari)
            history["nmi"].append(train_nmi)
            history["acc"].append(train_acc)
            history["val_ari"].append(val_ari)
            history["val_nmi"].append(val_nmi)
            history["val_acc"].append(val_acc)
            history["monitor_ari"].append(monitor_ari)
            history["monitor_nmi"].append(monitor_nmi)
            history["monitor_acc"].append(monitor_acc)

            if (epoch + 1) % print_every == 0:
                if val_stage2_loss is not None:
                    print(
                        f"Epoch {epoch+1:3d}/{stage2_epochs} - "
                        f"Train Loss: {avg_stage2_total:.4f}, "
                        f"Val Loss: {val_stage2_loss:.4f}, "
                        f"Spatial: {avg_spatial:.4f}"
                    )
                    if stage2_improved:
                        print(f"  → New best Val Loss: {best_stage2_loss:.4f}")
                    if use_monitor and monitor_ari > 0.0:
                        print(
                            f"  Monitor ARI: {monitor_ari:.4f}, NMI: {monitor_nmi:.4f}"
                        )
                else:
                    print(
                        f"Epoch {epoch+1:3d}/{stage2_epochs} - "
                        f"Loss: {avg_stage2_total:.4f}, "
                        f"Spatial: {avg_spatial:.4f}"
                    )
                    if stage2_improved:
                        print(f"  → New best Loss: {best_stage2_loss:.4f}")
                    if use_monitor and monitor_ari > 0.0:
                        print(
                            f"  Monitor ARI: {monitor_ari:.4f}, NMI: {monitor_nmi:.4f}"
                        )

            if (
                early_stopping_patience > 0
                and patience_counter >= early_stopping_patience
            ):
                print(f"\nEarly stopping triggered at epoch {epoch+1}")
                if val_stage2_loss is not None:
                    print(f"Best Stage 2 val loss: {best_stage2_loss:.4f}")
                else:
                    print(f"Best Stage 2 loss: {best_stage2_loss:.4f}")
                break

        if best_state is not None:
            self.load_state_dict(best_state)

        self.unfreeze_all()
        print("Stage 2 complete!\n")

        print("=" * 60)
        print(f"Stage 3: End-to-End Fine-tuning ({len(data_list)} slide(s))")
        print("=" * 60)

        optimizer3 = optim.AdamW(
            self.parameters(), lr=stage3_lr, weight_decay=weight_decay
        )

        best_stage3_loss = float("inf")
        best_state = None
        patience_counter = 0
        for epoch in range(stage3_epochs):

            epoch_metrics = []
            for data_obj in data_list:
                metrics = self.train_epoch(
                    data_obj,
                    optimizer3,
                    lambda_recon=lambda_recon,
                    lambda_vq=lambda_vq,
                    lambda_spatial=lambda_spatial,
                    lambda_align=lambda_align,
                    lambda_var=lambda_var,
                    target_var=target_var,
                    lambda_contrast=lambda_contrast,
                    contrast_num_neg=contrast_num_neg,
                    contrast_temperature=contrast_temperature,
                    lambda_dec=lambda_dec,
                    adaptive_spatial=adaptive_spatial,
                    spatial_threshold=spatial_threshold,
                    grad_clip=grad_clip,
                    device=device,
                )
                epoch_metrics.append(metrics)

            avg_total = np.mean([m["total"] for m in epoch_metrics])
            avg_recon = np.mean([m["recon"] for m in epoch_metrics])
            avg_vq = np.mean([m["vq"] for m in epoch_metrics])
            avg_spatial = np.mean([m["spatial"] for m in epoch_metrics])
            avg_align = np.mean([m.get("align", 0.0) for m in epoch_metrics])
            avg_var = np.mean([m.get("var", 0.0) for m in epoch_metrics])
            avg_contrast = np.mean([m.get("contrast", 0.0) for m in epoch_metrics])
            avg_dec = np.mean([m.get("dec", 0.0) for m in epoch_metrics])
            avg_perplexity = np.mean([m["perplexity"] for m in epoch_metrics])

            ari = 0.0
            nmi = 0.0
            acc = 0.0

            val_stage3_loss = None
            if use_validation:
                val_metrics = _compute_stage3_val_loss(val_data_list)
                if val_metrics is not None:
                    val_stage3_loss = val_metrics["total"]

            stage3_improved = False
            if val_stage3_loss is not None:
                if val_stage3_loss < best_stage3_loss - 1e-6:
                    best_stage3_loss = val_stage3_loss
                    patience_counter = 0
                    best_state = {
                        k: v.detach().cpu().clone()
                        for k, v in self.state_dict().items()
                    }
                    stage3_improved = True
                else:
                    patience_counter += 1
            else:
                if avg_total < best_stage3_loss - 1e-6:
                    best_stage3_loss = avg_total
                    patience_counter = 0
                    best_state = {
                        k: v.detach().cpu().clone()
                        for k, v in self.state_dict().items()
                    }
                    stage3_improved = True
                else:
                    patience_counter += 1

            if use_monitor:
                monitor_metrics = _average_metrics(monitor_data_list)
                if monitor_metrics is not None:
                    monitor_ari = monitor_metrics.get("ARI", 0.0)
                    monitor_nmi = monitor_metrics.get("NMI", 0.0)
                    monitor_acc = monitor_metrics.get("ACC", 0.0)
                else:
                    monitor_ari, monitor_nmi, monitor_acc = 0.0, 0.0, 0.0
            else:
                monitor_ari, monitor_nmi, monitor_acc = 0.0, 0.0, 0.0

            history["total_loss"].append(avg_total)
            history["recon_loss"].append(avg_recon)
            history["vq_loss"].append(avg_vq)
            history["spatial_loss"].append(avg_spatial)
            history["align_loss"].append(avg_align)
            history["var_loss"].append(avg_var)
            history["contrast_loss"].append(avg_contrast)
            history["cluster_loss"].append(0.0)
            history["dec_loss"].append(avg_dec)
            history["perplexity"].append(avg_perplexity)
            history["ari"].append(ari)
            history["nmi"].append(nmi)
            history["acc"].append(acc)
            history["val_total_loss"].append(
                val_stage3_loss if val_stage3_loss is not None else 0.0
            )
            history["monitor_ari"].append(monitor_ari)
            history["monitor_nmi"].append(monitor_nmi)
            history["monitor_acc"].append(monitor_acc)

            if (epoch + 1) % print_every == 0:
                if val_stage3_loss is not None:
                    print(
                        f"Epoch {epoch+1:3d}/{stage3_epochs} - "
                        f"Train Loss: {avg_total:.4f}, "
                        f"Val Loss: {val_stage3_loss:.4f}, "
                        f"Perplexity: {avg_perplexity:.2f}"
                    )
                    if stage3_improved:
                        print(f"  → New best Val Loss: {best_stage3_loss:.4f}")
                else:
                    print(
                        f"Epoch {epoch+1:3d}/{stage3_epochs} - "
                        f"Loss: {avg_total:.4f}, "
                        f"Perplexity: {avg_perplexity:.2f}"
                    )
                    if stage3_improved:
                        print(f"  → New best Loss: {best_stage3_loss:.4f}")
                if use_monitor and monitor_ari > 0.0:
                    print(f"  Monitor ARI: {monitor_ari:.4f}, NMI: {monitor_nmi:.4f}")

            if (
                stage3_early_stopping_patience > 0
                and patience_counter >= stage3_early_stopping_patience
            ):
                print(f"\nEarly stopping Stage 3 at epoch {epoch+1}")
                if val_stage3_loss is not None:
                    print(f"Best Stage 3 val loss: {best_stage3_loss:.4f}")
                else:
                    print(f"Best Stage 3 loss: {best_stage3_loss:.4f}")
                break

        if best_state is not None:
            self.load_state_dict(best_state)

            self.eval()
            with torch.no_grad():
                d0 = data_list[0]
                out = self(
                    d0.x.to(device), d0.edge_index.to(device), d0.edge_attr.to(device)
                )
                history["perplexity"][-1] = out["perplexity"].item()

        print("Stage 3 complete!\n")

        _restore_labels(stripped_labels)
        return history


if __name__ == "__main__":
    print("Testing VQVAE_GAT_HeatKernel model...")

    model = VQVAE_GAT_HeatKernel(
        n_genes=3000,
        latent_dim=64,
        codebook_size=512,
        commitment_cost=0.25,
        encoder_hidden_dims=[1024, 512],
        decoder_hidden_dims=[512, 1024],
        gat_hidden_dims=[64, 32, 32],
        gat_heads=[4, 4, 4],
        final_embedding_dim=64,
    )

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\nModel architecture:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")

    batch_size = 100
    n_genes = 3000
    num_edges = 500

    x = torch.randn(batch_size, n_genes)
    edge_index = torch.randint(0, batch_size, (2, num_edges))
    edge_attr = torch.rand(num_edges)

    print(f"\nInput shapes:")
    print(f"  Gene expression: {x.shape}")
    print(f"  Edge index: {edge_index.shape}")
    print(f"  Edge attributes: {edge_attr.shape}")

    output = model(x, edge_index, edge_attr)

    print(f"\nOutput shapes:")
    print(f"  Reconstructed expression: {output['x_recon'].shape}")
    print(f"  Continuous latent: {output['z'].shape}")
    print(f"  Quantized latent: {output['z_q'].shape}")
    print(f"  Final embedding: {output['embedding'].shape}")
    print(f"  Encoding indices: {output['encoding_indices'].shape}")

    print(f"\nLosses and metrics:")
    print(f"  VQ loss: {output['vq_loss'].item():.4f}")
    print(f"  Perplexity: {output['perplexity'].item():.2f}")

    model.freeze_gat()
    gat_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nAfter freezing GAT:")
    print(f"  Trainable parameters: {gat_trainable:,}")

    model.unfreeze_all()
    all_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nAfter unfreezing all:")
    print(f"  Trainable parameters: {all_trainable:,}")

    print("\nAll tests passed!")
