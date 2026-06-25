import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceFocalLoss(nn.Module):
    """
    Combined Dice + Focal loss with heavy pest class weighting.
    Designed for extreme imbalance (1.3% pest pixels).
    """
    def __init__(self, focal_gamma=2.0, focal_alpha=0.85,
                 dice_weight=0.6, focal_weight=0.4, smooth=1e-6):
        super().__init__()
        # alpha=0.85 means pest class gets 85% of the loss weight
        self.focal_alpha  = focal_alpha
        self.focal_gamma  = focal_gamma
        self.dice_weight  = dice_weight
        self.focal_weight = focal_weight
        self.smooth       = smooth

    def focal_loss(self, logits, targets):
        ce    = F.cross_entropy(logits, targets, reduction="none")
        pt    = torch.exp(-ce)
        # Handle alpha device
        alpha = torch.where(targets == 1,
                            torch.tensor(self.focal_alpha, device=logits.device),
                            torch.tensor(1 - self.focal_alpha, device=logits.device))
        return (alpha * (1 - pt) ** self.focal_gamma * ce).mean()

    def dice_loss(self, logits, targets):
        probs  = F.softmax(logits, dim=1)[:, 1]   # pest channel
        t      = (targets == 1).float()
        inter  = (probs * t).sum()
        return 1 - (2 * inter + self.smooth) / \
                   (probs.sum() + t.sum() + self.smooth)

    def forward(self, logits, targets):
        return (self.dice_weight  * self.dice_loss(logits, targets) +
                self.focal_weight * self.focal_loss(logits, targets))
