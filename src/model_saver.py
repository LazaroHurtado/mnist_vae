import os
import torch


class ModelSaver:
    def __init__(self, checkpoint_prefix, save_dir="checkpoints", save_interval=10):
        self.checkpoint_prefix = checkpoint_prefix
        self.save_dir = save_dir
        self.save_interval = save_interval

        self.best_val_loss = float("inf")

        os.makedirs(save_dir, exist_ok=True)

    def __call__(self, epoch, model, val_loss, **kwargs):
        if epoch % self.save_interval == 0:
            torch.save(
                model.state_dict(),
                f"{self.save_dir}/{self.checkpoint_prefix}_epoch_{epoch}.pth",
            )

        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            torch.save(
                model.state_dict(), f"{self.save_dir}/{self.checkpoint_prefix}.pth"
            )
