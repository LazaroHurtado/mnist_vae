from torch.nn.functional import binary_cross_entropy_with_logits, mse_loss, l1_loss
import torch
import wandb
import math
from enum import Enum

LOG2 = math.log(2)


class LossType(Enum):
    BCE = "bce"
    MSE = "mse"
    L1 = "l1"


class Criterion:
    def __init__(self, beta=0.01, warmup_epochs=20, loss_type=LossType.BCE):
        self.beta = beta
        self.warmup_epochs = warmup_epochs
        self.loss_fn = self._get_loss_function(loss_type)

    def __call__(self, outputs, means, log_vars, images, epoch):
        N, C, H, W = images.shape

        rec_loss = self.loss_fn(outputs, images, reduction="sum") / N
        kl = (-0.5 * torch.sum(1 + log_vars - means.pow(2) - log_vars.exp())) / N

        beta = self.beta
        if self.warmup_epochs > 0:
            beta *= min(1.0, epoch / self.warmup_epochs)
        loss = rec_loss + beta * kl

        raw_loss = rec_loss + kl
        bpd = raw_loss / (H * W * C * LOG2)
        wandb.log({"bpd": bpd.item(), "beta": beta, "epoch": epoch})

        return loss, rec_loss, beta * kl

    def _get_loss_function(self, loss_type):
        match loss_type:
            case LossType.BCE:
                return binary_cross_entropy_with_logits
            case LossType.MSE:
                return mse_loss
            case LossType.L1:
                return l1_loss
            case _:
                raise ValueError(f"Unsupported loss type: {loss_type}")
