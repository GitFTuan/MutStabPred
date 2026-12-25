"""Selected single-model LoRA primitive."""
from torch import nn
import torch

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0, dropout: float = 0.1):
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        self.base.requires_grad_(False)
        self.scale = alpha / rank
        self.lora_a = nn.Linear(base.in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, base.out_features, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.base(value) + self.lora_b(self.dropout(self.lora_a(value))) * self.scale

def inject_matching_lora(module: nn.Module, targets: tuple[str, ...], rank: int = 16, alpha: float = 16.0, dropout: float = 0.1) -> int:
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and any(target in name.lower() for target in targets):
            setattr(module, name, LoRALinear(child, rank, alpha, dropout))
            count += 1
        else:
            count += inject_matching_lora(child, targets, rank, alpha, dropout)
    return count

def inject_all_lora(module: nn.Module, rank: int = 16, alpha: float = 16.0, dropout: float = 0.1) -> int:
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, rank, alpha, dropout))
            count += 1
        else:
            count += inject_all_lora(child, rank, alpha, dropout)
    return count