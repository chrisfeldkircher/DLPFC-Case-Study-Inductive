import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class InfoNCELoss(nn.Module):

    def __init__(self, temperature: float = 0.07, normalize: bool = True):
        super().__init__()
        self.temperature = temperature
        self.normalize = normalize

    def forward(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
        negatives: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        batch_size = z1.size(0)

        if self.normalize:
            z1 = F.normalize(z1, dim=-1)
            z2 = F.normalize(z2, dim=-1)

        pos_sim = (z1 * z2).sum(dim=-1) / self.temperature

        if negatives is None:

            sim_matrix = torch.matmul(z1, z2.t()) / self.temperature

            mask = torch.eye(batch_size, device=z1.device).bool()
            sim_matrix = sim_matrix.masked_fill(mask, float("-inf"))

            logits = torch.cat([pos_sim.unsqueeze(1), sim_matrix], dim=1)
            labels = torch.zeros(batch_size, dtype=torch.long, device=z1.device)

        else:

            if self.normalize:
                negatives = F.normalize(negatives, dim=-1)

            neg_sim = (
                torch.bmm(negatives, z1.unsqueeze(-1)).squeeze(-1) / self.temperature
            )

            logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
            labels = torch.zeros(batch_size, dtype=torch.long, device=z1.device)

        loss = F.cross_entropy(logits, labels)
        return loss


def compute_positive_cosine_loss(
    z1: torch.Tensor, z2: torch.Tensor, normalize: bool = True
) -> torch.Tensor:

    if normalize:
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)

    cos_sim = (z1 * z2).sum(dim=-1)

    loss = (1.0 - cos_sim).mean()
    return loss


class CORALLoss(nn.Module):

    def __init__(self, class_conditional: bool = False):
        super().__init__()
        self.class_conditional = class_conditional

    def forward(
        self,
        source: torch.Tensor,
        target: torch.Tensor,
        source_labels: Optional[torch.Tensor] = None,
        target_labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        if (
            self.class_conditional
            and source_labels is not None
            and target_labels is not None
        ):

            unique_labels = torch.unique(torch.cat([source_labels, target_labels]))
            total_loss = 0.0
            num_classes = 0

            for label in unique_labels:
                source_mask = source_labels == label
                target_mask = target_labels == label

                if source_mask.sum() > 1 and target_mask.sum() > 1:
                    source_subset = source[source_mask]
                    target_subset = target[target_mask]

                    loss = self._coral_loss(source_subset, target_subset)
                    total_loss = total_loss + loss
                    num_classes += 1

            return total_loss / max(1, num_classes)
        else:

            return self._coral_loss(source, target)

    def _coral_loss(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:

        source_centered = source - source.mean(dim=0, keepdim=True)
        target_centered = target - target.mean(dim=0, keepdim=True)

        n_source = source.size(0)
        n_target = target.size(0)

        cov_source = torch.mm(source_centered.t(), source_centered) / (n_source - 1)
        cov_target = torch.mm(target_centered.t(), target_centered) / (n_target - 1)

        loss = torch.norm(cov_source - cov_target, p="fro") ** 2
        loss = loss / (4 * source.size(1) ** 2)

        return loss


class GradientReversalLayer(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.alpha * grad_output, None


class DomainDiscriminator(nn.Module):

    def __init__(
        self,
        input_dim: int,
        hidden_dims: list = [256, 128],
        num_domains: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()

        layers = []
        dims = [input_dim] + hidden_dims

        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))

        layers.append(nn.Linear(dims[-1], num_domains))

        self.discriminator = nn.Sequential(*layers)

    def forward(self, x, alpha: float = 1.0):

        x_reversed = GradientReversalLayer.apply(x, alpha)
        logits = self.discriminator(x_reversed)
        return logits


class SlideProbe(nn.Module):

    def __init__(self, input_dim: int, num_slides: int, hidden_dim: int = 128):
        super().__init__()
        self.probe = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_slides),
        )

    def forward(self, x):

        return self.probe(x)

    @torch.no_grad()
    def compute_accuracy(
        self, features: torch.Tensor, slide_ids: torch.Tensor
    ) -> float:

        self.eval()
        logits = self(features)
        preds = torch.argmax(logits, dim=-1)
        accuracy = (preds == slide_ids).float().mean().item()
        return accuracy


def curriculum_negatives(
    current_epoch: int,
    within_slide_epochs: int,
    z_gene: torch.Tensor,
    z_img: torch.Tensor,
    slide_ids: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:

    batch_size = z_gene.size(0)

    z_gene = F.normalize(z_gene, dim=-1)
    z_img = F.normalize(z_img, dim=-1)

    pos_sim = (z_gene * z_img).sum(dim=-1) / temperature

    sim_matrix = torch.matmul(z_gene, z_img.t()) / temperature

    if current_epoch < within_slide_epochs:

        same_slide_mask = slide_ids.unsqueeze(1) == slide_ids.unsqueeze(0)
        diag_mask = torch.eye(batch_size, device=z_gene.device).bool()
        neg_mask = same_slide_mask & ~diag_mask

        sim_matrix = sim_matrix.masked_fill(~neg_mask, float("-inf"))

    else:

        diag_mask = torch.eye(batch_size, device=z_gene.device).bool()
        sim_matrix = sim_matrix.masked_fill(diag_mask, float("-inf"))

    logits = torch.cat([pos_sim.unsqueeze(1), sim_matrix], dim=1)
    labels = torch.zeros(batch_size, dtype=torch.long, device=z_gene.device)

    loss = F.cross_entropy(logits, labels)
    return loss


if __name__ == "__main__":
    print("Testing alignment and domain adaptation utilities...")

    print("\nTesting InfoNCE...")
    infonce = InfoNCELoss(temperature=0.07)

    z1 = torch.randn(8, 64)
    z2 = torch.randn(8, 64)

    loss = infonce(z1, z2)
    print(f"  InfoNCE loss (in-batch negatives): {loss.item():.4f}")

    negatives = torch.randn(8, 5, 64)
    loss = infonce(z1, z2, negatives=negatives)
    print(f"  InfoNCE loss (explicit negatives): {loss.item():.4f}")

    print("\nTesting positive cosine loss...")
    cos_loss = compute_positive_cosine_loss(z1, z2)
    print(f"  Positive cosine loss: {cos_loss.item():.4f}")

    print("\nTesting CORAL...")
    coral = CORALLoss(class_conditional=False)

    source = torch.randn(50, 64)
    target = torch.randn(60, 64)

    loss = coral(source, target)
    print(f"  Global CORAL loss: {loss.item():.4f}")

    coral_cc = CORALLoss(class_conditional=True)
    source_labels = torch.randint(0, 3, (50,))
    target_labels = torch.randint(0, 3, (60,))

    loss = coral_cc(source, target, source_labels, target_labels)
    print(f"  Class-conditional CORAL loss: {loss.item():.4f}")

    print("\nTesting Domain Discriminator...")
    disc = DomainDiscriminator(input_dim=64, num_domains=3)

    features = torch.randn(10, 64)
    logits = disc(features, alpha=0.5)
    print(f"  Discriminator output shape: {logits.shape}")

    print("\nTesting Slide Probe...")
    probe = SlideProbe(input_dim=64, num_slides=5)

    features = torch.randn(20, 64)
    slide_ids = torch.randint(0, 5, (20,))

    logits = probe(features)
    print(f"  Probe output shape: {logits.shape}")

    accuracy = probe.compute_accuracy(features, slide_ids)
    print(f"  Probe accuracy (random): {accuracy:.4f}")

    print("\nTesting curriculum negatives...")
    z_gene = torch.randn(10, 64)
    z_img = torch.randn(10, 64)
    slide_ids = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 2])

    loss_within = curriculum_negatives(
        current_epoch=5,
        within_slide_epochs=20,
        z_gene=z_gene,
        z_img=z_img,
        slide_ids=slide_ids,
    )
    print(f"  Loss (within-slide negatives, epoch 5): {loss_within.item():.4f}")

    loss_cross = curriculum_negatives(
        current_epoch=25,
        within_slide_epochs=20,
        z_gene=z_gene,
        z_img=z_img,
        slide_ids=slide_ids,
    )
    print(f"  Loss (cross-slide negatives, epoch 25): {loss_cross.item():.4f}")

    print("\nAll tests passed!")
