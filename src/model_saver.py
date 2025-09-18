import os
import torch


class ModelSaver:
    def __init__(self, latent_dim, save_dir="checkpoints", save_interval=10):
        self.latent_dim = latent_dim
        self.save_dir = save_dir
        self.save_interval = save_interval

        self.best_val_loss = float("inf")

        os.makedirs(save_dir, exist_ok=True)

    def __call__(self, epoch, model, val_loss, early_stopping=False, **kwargs):
        if epoch % self.save_interval == 0 or early_stopping:
            torch.save(
                model.state_dict(),
                f"{self.save_dir}/vae_{self.latent_dim}_epoch_{epoch}.pth",
            )

        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            torch.save(model.state_dict(), f"{self.save_dir}/vae_{self.latent_dim}.pth")
