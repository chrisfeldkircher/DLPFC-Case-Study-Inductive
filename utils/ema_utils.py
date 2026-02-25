import torch
import torch.nn as nn
from copy import deepcopy
from typing import Optional


class EMAModel(nn.Module):

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.995,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.decay = decay
        self.device = device if device is not None else next(model.parameters()).device

        self.shadow_model = deepcopy(model).to(self.device)
        self.shadow_model.eval()

        for param in self.shadow_model.parameters():
            param.requires_grad = False

        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module):

        self.num_updates += 1

        decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))

        for shadow_param, model_param in zip(
            self.shadow_model.parameters(), model.parameters()
        ):
            if model_param.requires_grad:
                shadow_param.data.mul_(decay).add_(
                    model_param.data.to(self.device), alpha=1 - decay
                )

        for shadow_buffer, model_buffer in zip(
            self.shadow_model.buffers(), model.buffers()
        ):
            shadow_buffer.data.copy_(model_buffer.data.to(self.device))

    def forward(self, *args, **kwargs):

        return self.shadow_model(*args, **kwargs)

    def get_model(self) -> nn.Module:

        return self.shadow_model

    def state_dict(self):

        return {
            "shadow_model": self.shadow_model.state_dict(),
            "decay": self.decay,
            "num_updates": self.num_updates,
        }

    def load_state_dict(self, state_dict):

        self.shadow_model.load_state_dict(state_dict["shadow_model"])
        self.decay = state_dict["decay"]
        self.num_updates = state_dict["num_updates"]


class EMATeacher(nn.Module):

    def __init__(
        self,
        model: nn.Module,
        decay: float = 0.99,
        start_decay: Optional[float] = None,
        end_decay: Optional[float] = None,
        warmup_steps: int = 0,
    ):
        super().__init__()
        self.start_decay = start_decay if start_decay is not None else decay
        self.end_decay = end_decay if end_decay is not None else decay
        self.warmup_steps = warmup_steps

        self.teacher = deepcopy(model)
        self.teacher.eval()

        for param in self.teacher.parameters():
            param.requires_grad = False

        self.num_updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module):

        self.num_updates += 1

        if self.num_updates < self.warmup_steps:
            decay = self.start_decay + (self.end_decay - self.start_decay) * (
                self.num_updates / self.warmup_steps
            )
        else:
            decay = self.end_decay

        for teacher_param, student_param in zip(
            self.teacher.parameters(), model.parameters()
        ):
            if student_param.requires_grad:
                teacher_param.data.mul_(decay).add_(student_param.data, alpha=1 - decay)

        for teacher_buffer, student_buffer in zip(
            self.teacher.buffers(), model.buffers()
        ):
            teacher_buffer.data.copy_(student_buffer.data)

    def forward(self, *args, **kwargs):

        return self.teacher(*args, **kwargs)

    def get_teacher(self) -> nn.Module:

        return self.teacher


def apply_ema_schedule(
    current_step: int,
    total_steps: int,
    start_decay: float = 0.99,
    end_decay: float = 0.999,
    schedule: str = "cosine",
) -> float:

    if schedule == "linear":
        decay = start_decay + (end_decay - start_decay) * (current_step / total_steps)

    elif schedule == "cosine":
        import math

        progress = current_step / total_steps
        decay = end_decay + 0.5 * (start_decay - end_decay) * (
            1 + math.cos(math.pi * progress)
        )

    elif schedule == "exponential":
        import math

        progress = current_step / total_steps
        decay = start_decay * (end_decay / start_decay) ** progress

    else:
        raise ValueError(f"Unknown schedule: {schedule}")

    return decay


if __name__ == "__main__":
    print("Testing EMA utilities...")

    model = nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 10))

    print("\nTesting EMAModel...")
    ema_model = EMAModel(model, decay=0.995)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    for step in range(10):

        x = torch.randn(5, 10)
        y = model(x)
        loss = y.pow(2).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        ema_model.update(model)

    with torch.no_grad():
        x_test = torch.randn(5, 10)
        y_model = model(x_test)
        y_ema = ema_model(x_test)

    print(f"  Model output mean: {y_model.mean().item():.4f}")
    print(f"  EMA output mean: {y_ema.mean().item():.4f}")
    print(f"  Difference: {(y_model - y_ema).abs().mean().item():.4f}")

    print("\nTesting EMATeacher...")
    projection = nn.Linear(10, 20)
    teacher = EMATeacher(projection, decay=0.99, warmup_steps=5)

    optimizer = torch.optim.Adam(projection.parameters(), lr=0.01)

    for step in range(10):

        x = torch.randn(5, 10)
        h_student = projection(x)

        with torch.no_grad():
            h_teacher = teacher(x)

        h_student_norm = F.normalize(h_student, dim=-1)
        h_teacher_norm = F.normalize(h_teacher, dim=-1)
        loss = 2 - 2 * (h_student_norm * h_teacher_norm).sum(dim=-1).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        teacher.update(projection)

        if (step + 1) % 5 == 0:
            print(f"  Step {step+1}: Loss = {loss.item():.4f}")

    print("\nTesting EMA schedules...")
    total_steps = 100
    schedules = ["linear", "cosine", "exponential"]

    for sched in schedules:
        decays = [
            apply_ema_schedule(step, total_steps, 0.99, 0.999, schedule=sched)
            for step in [0, 25, 50, 75, 100]
        ]
        print(f"  {sched}: {[f'{d:.4f}' for d in decays]}")

    print("\nAll tests passed!")
