import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau
from torch_geometric.nn import GATv2Conv
import numpy as np
from sklearn.cluster import KMeans

from .vqvae import VectorQuantizer, VQVAEEncoder, VQVAEDecoder
from .model import PairNorm, drop_edge


class GatedFusion(nn.Module):
    def __init__(
        self,
        gene_dim,
        img_dim,
        fused_dim,
        gate_hidden=64,
        init_gene_bias=1.0,
        scalar_gate=False,
    ):
        super().__init__()
        self.proj_gene = nn.Linear(gene_dim, fused_dim)
        self.proj_img = nn.Linear(img_dim, fused_dim)
        self.scalar_gate = scalar_gate

        self.gate_hidden = nn.Linear(fused_dim * 2, gate_hidden)

        gate_out_dim = 1 if scalar_gate else fused_dim
        self.gate_out = nn.Linear(gate_hidden, gate_out_dim)

        nn.init.zeros_(self.gate_out.weight)
        nn.init.constant_(self.gate_out.bias, init_gene_bias)

    def forward(self, h_gene, h_img):
        h_g = self.proj_gene(h_gene)
        h_i = self.proj_img(h_img)

        concat = torch.cat([h_g, h_i], dim=-1)
        g = torch.sigmoid(self.gate_out(F.relu(self.gate_hidden(concat))))

        z_fused = g * h_g + (1 - g) * h_i

        return z_fused, g


class DINOResidualGate(nn.Module):
    def __init__(
        self, gene_dim, dino_dim, gate_hidden=64, init_bias=-2.0, max_beta=0.3
    ):
        super().__init__()
        self.max_beta = max_beta

        self.proj_dino = nn.Sequential(
            nn.Linear(dino_dim, gate_hidden),
            nn.ReLU(),
            nn.Linear(gate_hidden, gene_dim),
        )

        nn.init.zeros_(self.proj_dino[-1].weight)
        nn.init.zeros_(self.proj_dino[-1].bias)

        self.gate_mlp = nn.Sequential(
            nn.Linear(gene_dim + dino_dim, gate_hidden),
            nn.ReLU(),
            nn.Linear(gate_hidden, 1),
        )

        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.constant_(self.gate_mlp[-1].bias, init_bias)

    def forward(self, z, hist_features):
        m = self.proj_dino(hist_features)

        concat = torch.cat([z, hist_features], dim=-1)
        beta_raw = torch.sigmoid(self.gate_mlp(concat))

        beta = self.max_beta * beta_raw

        z_tilde = z + beta * m

        return z_tilde, beta


class GeneResidualAlpha(nn.Module):
    def __init__(self, init_value=0.1):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(init_value))

    def forward(self, h_new, h_old):

        return h_new + self.alpha * h_old


class VQVAE_GAT_DINOv2(nn.Module):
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
        gat_concat: list = None,
        gat_dropout: float = 0.2,
        gat_add_self_loops: bool = True,
        gat_residual: bool = False,
        img_dim: int = 1536,
        fused_dim: int = 64,
        gate_hidden: int = 64,
        ema_decay: float = 0.9,
        dropout: float = 0.1,
        pairnorm_scale: float = 1.0,
        use_edge_mlp: bool = False,
        dino_inject_levels: list = None,
        dino_gate_init_bias: float = -2.0,
        dino_gate_hidden: int = 64,
        dino_max_beta: float = 0.3,
        use_gene_residual: bool = False,
        gene_residual_init: float = 0.1,
        use_late_fusion: bool = True,
        late_fusion_scalar_gate: bool = True,
        late_fusion_init_bias: float = 1.0,
        late_gate_threshold: float = 0.05,
        modality_dropout_rate: float = 0.0,
    ):
        super().__init__()

        self.n_genes = n_genes
        self.latent_dim = latent_dim
        self.img_dim = img_dim
        self.fused_dim = fused_dim
        self.gat_residual = gat_residual
        self._vqvae_frozen = False
        self.use_edge_mlp = use_edge_mlp

        if use_edge_mlp:
            raise ValueError(
                "Phase A requires use_edge_mlp=False. "
                "EdgeMLP needs 7-dim edge features which complicates benchmarking. "
                "Use scalar heat kernel weights (E,1) for Phase A."
            )

        self.dino_inject_levels = (
            dino_inject_levels if dino_inject_levels is not None else [0, 1]
        )
        self.use_gene_residual = use_gene_residual
        self.dino_gate_init_bias = dino_gate_init_bias
        self.dino_gate_hidden = dino_gate_hidden
        self.dino_max_beta = dino_max_beta
        self.gene_residual_init = gene_residual_init

        self.use_late_fusion = use_late_fusion
        self.late_fusion_scalar_gate = late_fusion_scalar_gate
        self.late_fusion_init_bias = late_fusion_init_bias
        self.late_gate_threshold = late_gate_threshold
        self.modality_dropout_rate = modality_dropout_rate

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

        edge_dim = 1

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
                    edge_dim=edge_dim,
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

        gene_emb_dim = in_dim
        self.gene_emb_dim = gene_emb_dim

        level_dims = [latent_dim]
        temp_dim = latent_dim
        for i, (hidden_dim, heads, concat) in enumerate(
            zip(gat_hidden_dims, gat_heads, gat_concat)
        ):
            out_dim = hidden_dim * heads if concat else hidden_dim
            level_dims.append(out_dim)
            temp_dim = out_dim

        self.dino_gates = nn.ModuleDict()
        for level in self.dino_inject_levels:
            if level < len(level_dims):
                gate = DINOResidualGate(
                    gene_dim=level_dims[level],
                    dino_dim=img_dim,
                    gate_hidden=dino_gate_hidden,
                    init_bias=dino_gate_init_bias,
                    max_beta=dino_max_beta,
                )
                self.dino_gates[str(level)] = gate

        self.gene_residuals = nn.ModuleDict()
        if use_gene_residual:
            for i in range(len(gat_hidden_dims)):
                self.gene_residuals[str(i)] = GeneResidualAlpha(
                    init_value=gene_residual_init
                )

        self.img_layernorm = nn.LayerNorm(img_dim)
        self.img_projection = nn.Sequential(
            nn.Linear(img_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, fused_dim),
        )

        self.gated_fusion = GatedFusion(
            gene_dim=gene_emb_dim,
            img_dim=fused_dim,
            fused_dim=fused_dim,
            gate_hidden=gate_hidden,
            init_gene_bias=late_fusion_init_bias,
            scalar_gate=late_fusion_scalar_gate,
        )

        if gene_emb_dim != latent_dim:
            self.z_q_projection = nn.Linear(latent_dim, gene_emb_dim)
        else:
            self.z_q_projection = nn.Identity()

        self.align_proj_gene = nn.Sequential(
            nn.Linear(gene_emb_dim, 128), nn.ReLU(), nn.Linear(128, 128)
        )
        self.align_proj_img = nn.Sequential(
            nn.Linear(fused_dim, 128), nn.ReLU(), nn.Linear(128, 128)
        )

        self.align_temperature = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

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
            raise RuntimeError("Cluster centers not initialized.")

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

    def gat_forward(self, z_q, edge_index, edge_attr, hist_features=None):
        if edge_attr.dim() == 1:
            edge_emb = edge_attr.unsqueeze(-1)
        else:
            edge_emb = edge_attr[:, :1]

        if self.training and self.drop_edge_rate > 0:
            edge_index, edge_emb = drop_edge(
                edge_index, edge_emb, self.drop_edge_rate, training=True
            )

        h = z_q
        gate_betas = {}

        if hist_features is not None and "0" in self.dino_gates:
            h, beta = self.dino_gates["0"](h, hist_features)
            gate_betas["0"] = beta

        for i, gat_layer in enumerate(self.gat_layers):
            h_prev = h

            h = gat_layer(h, edge_index, edge_attr=edge_emb)
            h = self.gat_activation(h)

            if self.use_pairnorm:
                h = self.pair_norms[i](h)

            if i < len(self.gat_layers) - 1:
                h = self.gat_dropout(h)

            level = str(i + 1)
            if hist_features is not None and level in self.dino_gates:
                h, beta = self.dino_gates[level](h, hist_features)
                gate_betas[level] = beta

            if self.use_gene_residual and str(i) in self.gene_residuals:
                if h.size(1) == h_prev.size(1):
                    h = self.gene_residuals[str(i)](h, h_prev)

        if self.gat_residual:
            h = h + self.z_q_projection(z_q)

        return h, gate_betas

    def forward(self, x, edge_index, edge_attr, img_features=None, edge_weight=None):

        if img_features is not None:
            assert img_features.shape[0] == x.shape[0], (
                f"img_features has {img_features.shape[0]} spots but x has {x.shape[0]}. "
                "This means your DINO cache is misaligned with AnnData ordering."
            )

            img_features = img_features.to(device=x.device, dtype=x.dtype)

        z = self.encode(x)
        z_q, vq_loss, perplexity, encoding_indices = self.quantize(z)
        x_recon = self.decode(z_q)

        hist_features_norm = None
        if img_features is not None:
            hist_features_norm = self.img_layernorm(img_features)

        h_gene, dino_gate_betas = self.gat_forward(
            z_q, edge_index, edge_attr, hist_features_norm
        )

        gate_reg_loss = torch.tensor(0.0, device=x.device)
        if dino_gate_betas:
            all_betas = torch.cat([beta for beta in dino_gate_betas.values()], dim=0)

            cap_threshold = 0.8 * self.dino_max_beta
            gate_reg_loss = F.relu(all_betas - cap_threshold).mean()

        if edge_weight is None:
            if edge_attr.dim() > 1:
                edge_weight = edge_attr[:, 0]
            else:
                edge_weight = edge_attr

        gate_values = None
        late_fusion_gate_reg = torch.tensor(0.0, device=x.device)

        if img_features is not None:

            h_img = self.img_projection(hist_features_norm)
            h_img_out = h_img

            if not self.use_late_fusion:
                z_fused = self.gated_fusion.proj_gene(h_gene)
                gate_values = torch.ones(h_gene.size(0), 1, device=h_gene.device)
            else:

                z_fused, gate_values = self.gated_fusion(h_gene, h_img)

                late_gate_threshold = getattr(self, "late_gate_threshold", 0.05)
                late_fusion_gate_reg = F.relu(
                    (1 - gate_values) - late_gate_threshold
                ).mean()
        else:
            h_img_out = None
            z_fused = self.gated_fusion.proj_gene(h_gene)

        return {
            "x_recon": x_recon,
            "z": z,
            "z_q": z_q,
            "vq_loss": vq_loss,
            "perplexity": perplexity,
            "encoding_indices": encoding_indices,
            "h_gene": h_gene,
            "h_img": h_img_out,
            "embedding": z_fused,
            "gate_values": gate_values,
            "edge_weight": edge_weight,
            "dino_gate_betas": dino_gate_betas,
            "gate_reg_loss": gate_reg_loss,
            "late_fusion_gate_reg": late_fusion_gate_reg,
        }

    def get_embedding(self, x, edge_index, edge_attr, img_features=None):

        with torch.no_grad():
            output = self.forward(x, edge_index, edge_attr, img_features)
            return output["embedding"]

    def get_gate_betas(self, x, edge_index, edge_attr, img_features=None):

        with torch.no_grad():
            output = self.forward(x, edge_index, edge_attr, img_features)
            return output.get("dino_gate_betas", {})

    @torch.no_grad()
    def encode_graph(self, x, edge_index, edge_attr, img_features=None):

        was_training = self.training
        self.eval()

        try:

            if img_features is not None:
                assert img_features.shape[0] == x.shape[0], (
                    f"img_features has {img_features.shape[0]} spots but x has {x.shape[0]}. "
                    "This means your DINO cache is misaligned with AnnData ordering."
                )
                img_features = img_features.to(device=x.device, dtype=x.dtype)

            z = self.encode(x)
            z_q, _, _, _ = self.quantize(z)

            hist_features_norm = None
            if img_features is not None:
                hist_features_norm = self.img_layernorm(img_features)

            h_gene, dino_gate_betas = self.gat_forward(
                z_q, edge_index, edge_attr, hist_features_norm
            )

            gate_values = None
            if img_features is not None:
                h_img = self.img_projection(hist_features_norm)

                if not self.use_late_fusion:
                    z_fused = self.gated_fusion.proj_gene(h_gene)
                    gate_values = torch.ones(h_gene.size(0), 1, device=h_gene.device)
                else:
                    z_fused, gate_values = self.gated_fusion(h_gene, h_img)
            else:
                z_fused = self.gated_fusion.proj_gene(h_gene)

            gate_stats = {"dino_gate_betas": dino_gate_betas, "late_gate": gate_values}

            return z_fused, gate_stats
        finally:
            if was_training:
                self.train()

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

    def unfreeze_all(self):

        self._vqvae_frozen = False
        for param in self.parameters():
            param.requires_grad = True
        self.quantizer.update_ema = True

    def compute_cross_modal_loss(self, h_gene, h_img):

        if h_img is None:
            return torch.tensor(0.0, device=h_gene.device)

        z_gene = F.normalize(self.align_proj_gene(h_gene), dim=-1)
        z_img = F.normalize(self.align_proj_img(h_img), dim=-1)

        temperature = self.align_temperature.exp()

        logits = z_gene @ z_img.T * temperature

        n = h_gene.size(0)
        labels = torch.arange(n, device=h_gene.device)

        loss_g2i = F.cross_entropy(logits, labels)
        loss_i2g = F.cross_entropy(logits.T, labels)

        return (loss_g2i + loss_i2g) / 2

    def compute_spatial_loss(
        self, embedding, edge_index, edge_weight, adaptive=False, threshold=0.5
    ):

        if edge_weight.dim() > 1:
            edge_weight = edge_weight.squeeze(-1)

        src, dst = edge_index[0], edge_index[1]
        dist2 = torch.sum((embedding[src] - embedding[dst]) ** 2, dim=1)

        if adaptive:
            emb_norm = F.normalize(embedding, dim=1)
            cos_sim = (emb_norm[src] * emb_norm[dst]).sum(dim=1)
            adaptive_weight = torch.sigmoid((cos_sim - threshold) * 5.0)
            combined_weights = edge_weight * adaptive_weight
        else:
            combined_weights = edge_weight

        weight_sum = torch.sum(combined_weights) + 1e-8
        return torch.sum(combined_weights * dist2) / weight_sum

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

    def compute_loss(
        self,
        output,
        x_true,
        edge_index,
        lambda_recon=1.0,
        lambda_vq=1.0,
        lambda_spatial=0.1,
        lambda_var=0.0,
        target_var=1e-2,
        lambda_contrast=0.0,
        contrast_num_neg=5,
        contrast_temperature=0.2,
        lambda_dec=0.0,
        lambda_cross_modal=0.0,
        lambda_gate=0.0,
        lambda_late_gate=0.0,
        adaptive_spatial=False,
        spatial_threshold=0.5,
    ):

        recon_loss = F.mse_loss(output["x_recon"], x_true)

        vq_loss = output["vq_loss"]

        edge_weight = output["edge_weight"]

        if lambda_spatial > 0:
            spatial_loss = self.compute_spatial_loss(
                output["h_gene"],
                edge_index,
                edge_weight,
                adaptive=adaptive_spatial,
                threshold=spatial_threshold,
            )
        else:
            spatial_loss = torch.tensor(0.0, device=x_true.device)

        if lambda_cross_modal > 0 and output["h_img"] is not None:
            cross_modal_loss = self.compute_cross_modal_loss(
                output["h_gene"], output["h_img"]
            )
        else:
            cross_modal_loss = torch.tensor(0.0, device=x_true.device)

        if lambda_var > 0:
            var_loss = self.compute_variance_loss(output["embedding"], target_var)
        else:
            var_loss = torch.tensor(0.0, device=x_true.device)

        if lambda_contrast > 0:
            contrast_loss = self.compute_contrastive_loss(
                output["h_gene"],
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

        gate_loss = output.get("gate_reg_loss", torch.tensor(0.0, device=x_true.device))
        late_gate_loss = output.get(
            "late_fusion_gate_reg", torch.tensor(0.0, device=x_true.device)
        )

        loss_terms = []
        if lambda_recon > 0:
            loss_terms.append(lambda_recon * recon_loss)
        if lambda_vq > 0:
            loss_terms.append(lambda_vq * vq_loss)
        if lambda_spatial > 0:
            loss_terms.append(lambda_spatial * spatial_loss)
        if lambda_cross_modal > 0:
            loss_terms.append(lambda_cross_modal * cross_modal_loss)
        if lambda_var > 0:
            loss_terms.append(lambda_var * var_loss)
        if lambda_contrast > 0:
            loss_terms.append(lambda_contrast * contrast_loss)
        if lambda_dec > 0 and self.cluster_centers is not None:
            loss_terms.append(lambda_dec * dec_loss)
        if lambda_gate > 0:
            loss_terms.append(lambda_gate * gate_loss)
        if lambda_late_gate > 0:
            loss_terms.append(lambda_late_gate * late_gate_loss)

        total_loss = (
            sum(loss_terms)
            if loss_terms
            else torch.tensor(0.0, device=x_true.device, requires_grad=True)
        )

        gate_mean = 0.0
        if output["gate_values"] is not None:
            gate_mean = output["gate_values"].mean().item()

        dino_beta_means = {}
        if output.get("dino_gate_betas"):
            for level, beta in output["dino_gate_betas"].items():
                dino_beta_means[f"beta_L{level}"] = beta.mean().item()

        metrics = {
            "recon": recon_loss.item(),
            "vq": vq_loss.item(),
            "spatial": spatial_loss.item(),
            "cross_modal": cross_modal_loss.item(),
            "var": var_loss.item(),
            "contrast": contrast_loss.item(),
            "dec": dec_loss.item(),
            "gate_reg": gate_loss.item() if torch.is_tensor(gate_loss) else gate_loss,
            "late_gate_reg": (
                late_gate_loss.item()
                if torch.is_tensor(late_gate_loss)
                else late_gate_loss
            ),
            "total": total_loss.item(),
            "perplexity": output["perplexity"].item(),
            "gate_mean": gate_mean,
            **dino_beta_means,
        }

        return total_loss, metrics

    def train_epoch(
        self,
        data,
        optimizer,
        img_features=None,
        lambda_recon=1.0,
        lambda_vq=1.0,
        lambda_spatial=0.1,
        lambda_cross_modal=0.0,
        lambda_var=0.0,
        target_var=1e-2,
        lambda_contrast=0.0,
        contrast_num_neg=5,
        contrast_temperature=0.2,
        lambda_dec=0.0,
        lambda_gate=0.0,
        lambda_late_gate=0.0,
        adaptive_spatial=False,
        spatial_threshold=0.5,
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

        if img_features is not None:
            img_features = img_features.to(device)

        output = self(x, edge_index, edge_attr, img_features)

        loss, metrics = self.compute_loss(
            output,
            x,
            edge_index,
            lambda_recon=lambda_recon,
            lambda_vq=lambda_vq,
            lambda_spatial=lambda_spatial,
            lambda_cross_modal=lambda_cross_modal,
            lambda_var=lambda_var,
            target_var=target_var,
            lambda_contrast=lambda_contrast,
            contrast_num_neg=contrast_num_neg,
            contrast_temperature=contrast_temperature,
            lambda_dec=lambda_dec,
            lambda_gate=lambda_gate,
            lambda_late_gate=lambda_late_gate,
            adaptive_spatial=adaptive_spatial,
            spatial_threshold=spatial_threshold,
        )

        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=grad_clip)
        optimizer.step()

        return metrics

    @torch.no_grad()
    def evaluate(self, data, n_clusters=7, device="cpu", img_features=None):

        was_training = self.training
        self.eval()

        try:
            x = data.x.to(device)
            edge_index = data.edge_index.to(device)
            edge_attr = data.edge_attr.to(device)

            if img_features is not None:
                img_features = img_features.to(device)

            embedding = self.get_embedding(x, edge_index, edge_attr, img_features)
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

    def fit(
        self,
        data_dict,
        img_features_dict=None,
        stage1_epochs=200,
        stage2_epochs=300,
        stage3_epochs=100,
        stage1_lr=1e-3,
        stage2_lr=1e-3,
        stage3_lr=1e-4,
        lambda_recon=1.0,
        lambda_vq=1.0,
        lambda_spatial=0.1,
        lambda_cross_modal=0.0,
        lambda_gate=0.001,
        lambda_late_gate=0.001,
        lambda_var=0.0,
        target_var=1e-2,
        stage2_lambda_spatial=0.1,
        stage2_lambda_cross_modal=0.0,
        stage2_lambda_var=1e-3,
        stage2_adaptive_spatial=True,
        stage2_spatial_threshold=0.3,
        adaptive_spatial=False,
        spatial_threshold=0.5,
        grad_clip=1.0,
        weight_decay=1e-4,
        device="cpu",
        print_every=20,
        n_clusters=7,
        early_stopping_patience=30,
        stage3_early_stopping_patience=30,
    ):

        self.to(device)

        if isinstance(data_dict, dict):
            data_list = list(data_dict.values())
            slide_ids = list(data_dict.keys())
        else:
            data_list = [data_dict]
            slide_ids = ["single"]
            data_dict = {"single": data_dict}

        if img_features_dict is not None:
            img_list = [img_features_dict.get(sid) for sid in slide_ids]
        else:
            img_list = [None] * len(data_list)

        history = {
            "total_loss": [],
            "recon_loss": [],
            "vq_loss": [],
            "spatial_loss": [],
            "cross_modal_loss": [],
            "perplexity": [],
        }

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

        for epoch in range(stage1_epochs):
            epoch_metrics = []
            for data_obj in data_list:
                metrics = self.train_epoch(
                    data_obj,
                    optimizer1,
                    img_features=None,
                    lambda_recon=lambda_recon,
                    lambda_vq=lambda_vq,
                    lambda_spatial=0.0,
                    lambda_cross_modal=0.0,
                    grad_clip=grad_clip,
                    device=device,
                )
                epoch_metrics.append(metrics)

            scheduler1.step()

            avg_recon = np.mean([m["recon"] for m in epoch_metrics])
            avg_vq = np.mean([m["vq"] for m in epoch_metrics])
            avg_perplexity = np.mean([m["perplexity"] for m in epoch_metrics])

            history["recon_loss"].append(avg_recon)
            history["vq_loss"].append(avg_vq)
            history["perplexity"].append(avg_perplexity)

            if (epoch + 1) % print_every == 0:
                print(
                    f"Epoch {epoch+1:3d}/{stage1_epochs} - "
                    f"Recon: {avg_recon:.4f}, VQ: {avg_vq:.4f}, "
                    f"Perplexity: {avg_perplexity:.2f}"
                )

        self.unfreeze_all()
        print("Stage 1 complete!\n")

        print("=" * 60)
        print(f"Stage 2: GAT + Fusion Training ({len(data_list)} slide(s))")
        print("=" * 60)

        self.freeze_vqvae()
        optimizer2 = optim.AdamW(
            filter(lambda p: p.requires_grad, self.parameters()),
            lr=stage2_lr,
            weight_decay=weight_decay,
        )
        scheduler2 = ReduceLROnPlateau(optimizer2, mode="min", patience=20, factor=0.5)

        best_loss = float("inf")
        patience_counter = 0
        best_state = None

        for epoch in range(stage2_epochs):
            epoch_metrics = []
            for data_obj, img_feat in zip(data_list, img_list):
                metrics = self.train_epoch(
                    data_obj,
                    optimizer2,
                    img_features=img_feat,
                    lambda_recon=0.0,
                    lambda_vq=0.0,
                    lambda_spatial=stage2_lambda_spatial,
                    lambda_cross_modal=stage2_lambda_cross_modal,
                    lambda_gate=lambda_gate,
                    lambda_late_gate=lambda_late_gate,
                    lambda_var=stage2_lambda_var,
                    target_var=target_var,
                    adaptive_spatial=stage2_adaptive_spatial,
                    spatial_threshold=stage2_spatial_threshold,
                    grad_clip=grad_clip,
                    device=device,
                )
                epoch_metrics.append(metrics)

            avg_spatial = np.mean([m["spatial"] for m in epoch_metrics])
            avg_cross_modal = np.mean([m["cross_modal"] for m in epoch_metrics])
            avg_total = np.mean([m["total"] for m in epoch_metrics])

            scheduler2.step(avg_total)

            history["spatial_loss"].append(avg_spatial)
            history["cross_modal_loss"].append(avg_cross_modal)
            history["total_loss"].append(avg_total)

            if avg_total < best_loss - 1e-6:
                best_loss = avg_total
                patience_counter = 0
                best_state = {
                    k: v.detach().cpu().clone() for k, v in self.state_dict().items()
                }
            else:
                patience_counter += 1

            if (epoch + 1) % print_every == 0:
                beta_str = ", ".join(
                    [
                        f"{k}={v:.3f}"
                        for k, v in epoch_metrics[0].items()
                        if k.startswith("beta_")
                    ]
                )
                print(
                    f"Epoch {epoch+1:3d}/{stage2_epochs} - "
                    f"Spatial: {avg_spatial:.4f}, CM: {avg_cross_modal:.4f}, "
                    f"Total: {avg_total:.4f}" + (f", {beta_str}" if beta_str else "")
                )

            if (
                early_stopping_patience > 0
                and patience_counter >= early_stopping_patience
            ):
                print(f"\nEarly stopping at epoch {epoch+1}")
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

        best_loss = float("inf")
        patience_counter = 0
        best_state = None

        for epoch in range(stage3_epochs):
            epoch_metrics = []
            for data_obj, img_feat in zip(data_list, img_list):
                metrics = self.train_epoch(
                    data_obj,
                    optimizer3,
                    img_features=img_feat,
                    lambda_recon=lambda_recon,
                    lambda_vq=lambda_vq,
                    lambda_spatial=lambda_spatial,
                    lambda_cross_modal=lambda_cross_modal,
                    lambda_gate=lambda_gate,
                    lambda_late_gate=lambda_late_gate,
                    lambda_var=lambda_var,
                    target_var=target_var,
                    adaptive_spatial=adaptive_spatial,
                    spatial_threshold=spatial_threshold,
                    grad_clip=grad_clip,
                    device=device,
                )
                epoch_metrics.append(metrics)

            avg_total = np.mean([m["total"] for m in epoch_metrics])
            avg_recon = np.mean([m["recon"] for m in epoch_metrics])
            avg_perplexity = np.mean([m["perplexity"] for m in epoch_metrics])

            history["total_loss"].append(avg_total)
            history["recon_loss"].append(avg_recon)
            history["perplexity"].append(avg_perplexity)

            if avg_total < best_loss - 1e-6:
                best_loss = avg_total
                patience_counter = 0
                best_state = {
                    k: v.detach().cpu().clone() for k, v in self.state_dict().items()
                }
            else:
                patience_counter += 1

            if (epoch + 1) % print_every == 0:
                print(
                    f"Epoch {epoch+1:3d}/{stage3_epochs} - "
                    f"Total: {avg_total:.4f}, Recon: {avg_recon:.4f}, "
                    f"Perplexity: {avg_perplexity:.2f}"
                )

            if (
                stage3_early_stopping_patience > 0
                and patience_counter >= stage3_early_stopping_patience
            ):
                print(f"\nEarly stopping Stage 3 at epoch {epoch+1}")
                break

        if best_state is not None:
            self.load_state_dict(best_state)

        print("Stage 3 complete!\n")

        return history


if __name__ == "__main__":
    print("Testing VQVAE_GAT_DINOv2 model (Phase A)...")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = VQVAE_GAT_DINOv2(
        n_genes=3000,
        latent_dim=64,
        img_dim=1536,
        fused_dim=64,
        gat_hidden_dims=[64, 32, 32],
        gat_heads=[4, 4, 4],
        use_edge_mlp=False,
        dino_inject_levels=[0, 1],
        dino_gate_init_bias=-2.0,
        use_late_fusion=True,
        late_fusion_scalar_gate=True,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    print(f"Gene embedding dim: {model.gene_emb_dim}")
    print(f"Injection levels: {model.dino_inject_levels}")
    print(
        f"Late fusion: {model.use_late_fusion}, scalar gate: {model.late_fusion_scalar_gate}"
    )

    batch_size = 100
    x = torch.randn(batch_size, 3000).to(device)
    edge_index = torch.randint(0, batch_size, (2, 500)).to(device)
    edge_attr = torch.rand(500, 1).to(device)
    img_features = torch.randn(batch_size, 1536).to(device)

    print("\n--- Forward Pass ---")
    output = model(x, edge_index, edge_attr, img_features)

    print(f"Gene embedding (h_gene): {output['h_gene'].shape}")
    print(f"Image embedding (h_img): {output['h_img'].shape}")
    print(f"Fused embedding: {output['embedding'].shape}")
    print(f"Edge weight shape: {output['edge_weight'].shape}")
    print(f"VQ loss: {output['vq_loss'].item():.4f}")

    if output["gate_values"] is not None:
        print(
            f"Late fusion gate (gene weight): mean={output['gate_values'].mean().item():.4f}"
        )

    for level, beta in output["dino_gate_betas"].items():
        print(f"Injection gate β_L{level}: mean={beta.mean().item():.4f}")

    print("\n--- Loss Computation ---")
    total_loss, metrics = model.compute_loss(
        output,
        x,
        edge_index,
        lambda_recon=1.0,
        lambda_vq=1.0,
        lambda_spatial=0.05,
        lambda_gate=1e-3,
        lambda_late_gate=1e-3,
    )
    print(f"Total loss: {metrics['total']:.4f}")
    print(f"Gate reg: {metrics['gate_reg']:.4f}")
    print(f"Late gate reg: {metrics['late_gate_reg']:.4f}")

    print("\nPhase A model tests passed!")
