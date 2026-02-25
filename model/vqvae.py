import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        commitment_cost: float = 0.25,
        decay: float = 0.99,
        epsilon: float = 1e-5,
    ):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        self.decay = decay
        self.epsilon = epsilon
        self.update_ema = True

        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1 / num_embeddings, 1 / num_embeddings)

        self.register_buffer("ema_cluster_size", torch.zeros(num_embeddings))
        self.register_buffer("ema_w", self.embedding.weight.data.clone())

    def forward(self, z):

        input_shape = z.shape

        z_flattened = z.view(-1, self.embedding_dim)

        distances = (
            torch.sum(z_flattened**2, dim=1, keepdim=True)
            + torch.sum(self.embedding.weight**2, dim=1)
            - 2 * torch.matmul(z_flattened, self.embedding.weight.t())
        )

        encoding_indices = torch.argmin(distances, dim=1)
        encodings = F.one_hot(encoding_indices, self.num_embeddings).float()

        z_q = F.embedding(encoding_indices, self.embedding.weight)
        z_q = z_q.view(input_shape)

        if self.training and self.update_ema:

            self.ema_cluster_size = self.ema_cluster_size * self.decay + (
                1 - self.decay
            ) * torch.sum(encodings, dim=0)

            n = torch.sum(self.ema_cluster_size)
            self.ema_cluster_size = (
                (self.ema_cluster_size + self.epsilon)
                / (n + self.num_embeddings * self.epsilon)
                * n
            )

            dw = torch.matmul(encodings.t(), z_flattened)
            self.ema_w = self.ema_w * self.decay + (1 - self.decay) * dw

            self.embedding.weight.data = self.ema_w / self.ema_cluster_size.unsqueeze(1)

            usage_threshold = 1.0
            dead_codes = self.ema_cluster_size < usage_threshold
            n_dead = dead_codes.sum().item()

            if n_dead > 0:

                n_samples = z_flattened.shape[0]
                if n_samples >= n_dead:
                    random_indices = torch.randperm(
                        n_samples, device=z_flattened.device
                    )[:n_dead]
                    self.embedding.weight.data[dead_codes] = z_flattened[random_indices]

                    self.ema_cluster_size[dead_codes] = 1.0
                    self.ema_w[dead_codes] = z_flattened[random_indices]

        q_latent_loss = F.mse_loss(z_q.detach(), z)

        e_latent_loss = F.mse_loss(z_q, z.detach())

        loss = q_latent_loss + self.commitment_cost * e_latent_loss

        z_q = z + (z_q - z).detach()

        avg_probs = torch.mean(encodings, dim=0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))

        return z_q, loss, perplexity, encoding_indices


class VQVAEEncoder(nn.Module):

    def __init__(
        self,
        input_dim: int = 3000,
        hidden_dims: list = [1024, 512],
        latent_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()

        dims = [input_dim] + hidden_dims + [latent_dim]

        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))

            if i < len(dims) - 2:
                layers.append(nn.BatchNorm1d(dims[i + 1]))
                layers.append(nn.ReLU(inplace=True))
                layers.append(nn.Dropout(dropout))

        self.encoder = nn.Sequential(*layers)

    def forward(self, x):

        return self.encoder(x)


class VQVAEDecoder(nn.Module):

    def __init__(
        self,
        latent_dim: int = 64,
        hidden_dims: list = [512, 1024],
        output_dim: int = 3000,
        dropout: float = 0.1,
    ):
        super().__init__()

        dims = [latent_dim] + hidden_dims + [output_dim]

        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))

            if i < len(dims) - 2:
                layers.append(nn.BatchNorm1d(dims[i + 1]))
                layers.append(nn.ReLU(inplace=True))
                layers.append(nn.Dropout(dropout))

        self.decoder = nn.Sequential(*layers)

    def forward(self, z_q):

        return self.decoder(z_q)


if __name__ == "__main__":
    print("Testing VQ-VAE components...")

    batch_size = 100
    embedding_dim = 64
    num_embeddings = 512

    quantizer = VectorQuantizer(num_embeddings, embedding_dim)
    z = torch.randn(batch_size, embedding_dim)
    z_q, loss, perplexity, indices = quantizer(z)

    print(f"VectorQuantizer:")
    print(f"  Input shape: {z.shape}")
    print(f"  Output shape: {z_q.shape}")
    print(f"  Loss: {loss.item():.4f}")
    print(f"  Perplexity: {perplexity.item():.2f}")
    print(f"  Unique codes used: {len(torch.unique(indices))}/{num_embeddings}")

    encoder = VQVAEEncoder(input_dim=3000, hidden_dims=[1024, 512], latent_dim=64)
    x = torch.randn(batch_size, 3000)
    z = encoder(x)

    print(f"\nVQVAEEncoder:")
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {z.shape}")

    decoder = VQVAEDecoder(latent_dim=64, hidden_dims=[512, 1024], output_dim=3000)
    x_recon = decoder(z_q)

    print(f"\nVQVAEDecoder:")
    print(f"  Input shape: {z_q.shape}")
    print(f"  Output shape: {x_recon.shape}")

    print("\nAll tests passed!")
