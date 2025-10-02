import torch
from torch.optim import Adam
from loss_curves import LossCurves
from trainer import Trainer, HookType
from model.vae import VAE
from lr_scheduler import WarmupStepLRScheduler
from criterion import Criterion, LossType
from model_saver import ModelSaver
from fire import Fire
import wandb
from vae_data_loader import VAEDataLoader, DatasetType


def main(
    latent_dim: int = 64,
    hidden_size: int = 128,
    conv_blocks: int = 1,
    kl_beta: float = 1.0,
    kl_warmup: int = 0,
    epochs: int = 100,
    dataset: str = DatasetType.MNIST.value,
    loss_type: str = "bce",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset = DatasetType(dataset)
    loss_type = LossType(loss_type)

    dataloader = VAEDataLoader.from_dataset_type(dataset)
    train_loader = dataloader.get_dataloader(batch_size=1024, train=True)
    test_loader = dataloader.get_dataloader(batch_size=2048, train=False)

    wandb_run_name = f"{dataset.value}_{loss_type.value}_{latent_dim}d_{hidden_size}h_{conv_blocks}cb"
    wandb.init(
        project="mnist-autoencoder",
        name=wandb_run_name,
        config={
            "latent_dim": latent_dim,
            "hidden_size": hidden_size,
            "kl_beta": kl_beta,
            "kl_warmup": kl_warmup,
            "conv_blocks": conv_blocks,
            "dataset": dataset.value,
            "epochs": epochs,
        },
    )

    model = VAE(
        in_channels=dataset.num_channels(),
        latent_dim=latent_dim,
        hidden_size=hidden_size,
        conv_blocks=conv_blocks,
    ).to(device, non_blocking=True)
    model.compile()

    optimizer = Adam(model.parameters(), lr=0.0001, fused=True)
    scheduler = WarmupStepLRScheduler(
        optimizer, warmup_epochs=7, step_size=15, gamma=0.8
    )
    criterion = Criterion(beta=kl_beta, warmup_epochs=kl_warmup, loss_type=loss_type)

    trainer = Trainer(
        model,
        optimizer,
        scheduler,
        criterion,
        train_loader,
        test_loader,
        device,
    )

    loss_curves = LossCurves()
    model_saver = ModelSaver(checkpoint_prefix=wandb_run_name, save_interval=50)
    trainer.add_hooks(HookType.POST_EPOCH, model_saver, loss_curves)

    trainer.train(epochs=epochs)
    loss_curves.plot_losses(file_name=wandb_run_name)

    wandb.finish()


if __name__ == "__main__":
    Fire(main)
