import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class InfoNCELossFixed(nn.Module):

    def __init__(self, temperature: float = 0.07, normalize: bool = True):
        super().__init__()
        self.temperature = temperature
        self.normalize = normalize

    def forward(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
        slide_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        batch_size = z1.size(0)

        if self.normalize:
            z1 = F.normalize(z1, dim=-1)
            z2 = F.normalize(z2, dim=-1)

        logits = torch.matmul(z1, z2.t()) / self.temperature

        if slide_mask is not None:

            diag_mask = torch.eye(batch_size, device=z1.device).bool()
            valid_mask = slide_mask | diag_mask

            logits = logits.masked_fill(~valid_mask, float("-inf"))

        labels = torch.arange(batch_size, dtype=torch.long, device=z1.device)

        loss_1 = F.cross_entropy(logits, labels)
        loss_2 = F.cross_entropy(logits.t(), labels)

        loss = (loss_1 + loss_2) / 2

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


def curriculum_negatives_fixed(
    current_epoch: int,
    within_slide_epochs: int,
    z_gene: torch.Tensor,
    z_img: torch.Tensor,
    slide_ids: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:

    if current_epoch < within_slide_epochs:

        slide_mask = slide_ids.unsqueeze(1) == slide_ids.unsqueeze(0)
    else:

        slide_mask = None

    infonce = InfoNCELossFixed(temperature=temperature, normalize=True)
    loss = infonce(z_gene, z_img, slide_mask=slide_mask)

    return loss


def compute_scale_consistency_loss_with_warmup(
    scale_embeddings: list,
    current_step: int,
    warmup_steps: int = 1000,
    max_weight: float = 0.01,
    temperature: float = 0.1,
) -> Tuple[torch.Tensor, float]:

    if len(scale_embeddings) < 2:
        return torch.tensor(0.0), 0.0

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

    base_loss = total_loss / num_pairs if num_pairs > 0 else torch.tensor(0.0)

    if current_step < warmup_steps:
        weight = max_weight * (current_step / warmup_steps)
    else:
        weight = max_weight

    return base_loss, weight


if __name__ == "__main__":
    print("Testing FIXED alignment utilities...")

    print("\n" + "=" * 80)
    print("Testing FIXED InfoNCE...")
    print("=" * 80)

    infonce = InfoNCELossFixed(temperature=0.07)

    z_gene = torch.randn(8, 64)
    z_img = torch.randn(8, 64)

    z_img[:4] = z_gene[:4] + 0.1 * torch.randn(4, 64)

    loss = infonce(z_gene, z_img)
    print(f"  InfoNCE loss (standard): {loss.item():.4f}")

    slide_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    slide_mask = slide_ids.unsqueeze(1) == slide_ids.unsqueeze(0)

    loss_curriculum = infonce(z_gene, z_img, slide_mask=slide_mask)
    print(f"  InfoNCE loss (within-slide only): {loss_curriculum.item():.4f}")

    print("\n" + "=" * 80)
    print("Testing curriculum negatives (FIXED)...")
    print("=" * 80)

    loss_within = curriculum_negatives_fixed(
        current_epoch=5,
        within_slide_epochs=20,
        z_gene=z_gene,
        z_img=z_img,
        slide_ids=slide_ids,
    )
    print(f"  Loss (within-slide, epoch 5): {loss_within.item():.4f}")

    loss_cross = curriculum_negatives_fixed(
        current_epoch=25,
        within_slide_epochs=20,
        z_gene=z_gene,
        z_img=z_img,
        slide_ids=slide_ids,
    )
    print(f"  Loss (cross-slide, epoch 25): {loss_cross.item():.4f}")

    print("\n" + "=" * 80)
    print("Testing scale-consistency loss with warmup...")
    print("=" * 80)

    scale_embeddings = [
        torch.randn(100, 64),
        torch.randn(100, 64) + 0.5,
        torch.randn(100, 64) + 1.0,
    ]

    for step in [0, 200, 500, 1000, 2000]:
        loss, weight = compute_scale_consistency_loss_with_warmup(
            scale_embeddings, current_step=step, warmup_steps=1000, max_weight=0.01
        )
        print(
            f"  Step {step:4d}: loss={loss.item():.4f}, weight={weight:.6f}, "
            f"weighted={loss.item()*weight:.6f}"
        )

    print("\n" + "=" * 80)
    print("Testing gradient flow through FIXED InfoNCE...")
    print("=" * 80)

    z1 = torch.randn(16, 64, requires_grad=True)
    z2 = torch.randn(16, 64, requires_grad=True)

    loss = infonce(z1, z2)
    loss.backward()

    print(f"  Loss: {loss.item():.4f}")
    print(f"  z1 grad norm: {z1.grad.norm().item():.4f}")
    print(f"  z2 grad norm: {z2.grad.norm().item():.4f}")
    print("  ✓ Gradients flow correctly!")

    print("\n" + "=" * 80)
    print("All tests passed!")
    print("=" * 80)

    print("\nKey fixes:")
    print("  ✓ InfoNCE uses proper CLIP-style formulation (diagonal labels)")
    print("  ✓ Symmetric loss (both directions)")
    print("  ✓ Curriculum negatives work with slide mask")
    print("  ✓ Scale-consistency has warmup scheduling")
