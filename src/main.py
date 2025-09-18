import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.nn.functional import l1_loss
from torch.optim.lr_scheduler import StepLR
from torch.optim import Adam
from early_stopping import EarlyStopping
from loss_curves import LossCurves
from trainer import Trainer, HookType
from model.vae import VAE
from model_saver import ModelSaver
from fire import Fire


def build_dataloader(batch_size, train=True):
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    dataset = datasets.MNIST(
        root="./data", train=train, download=True, transform=transform
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=8,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True,
    )
    return dataloader


def criterion(outputs, means, log_vars, images, beta=0.01):
    N = images.size(0)

    rec_loss = l1_loss(outputs, images, reduction="mean")
    kl = -0.5 * torch.sum(1 + log_vars - means.pow(2) - log_vars.exp()) / N

    return rec_loss + beta * kl


def main(latent_dim: int = 64, epochs: int = 100):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader = build_dataloader(batch_size=1024, train=True)
    test_loader = build_dataloader(batch_size=2048, train=False)

    model = VAE(latent_dim).to(device, non_blocking=True)
    model.compile()

    optimizer = Adam(model.parameters(), lr=0.001, fused=True)
    scheduler = StepLR(optimizer, step_size=10, gamma=0.8)
    early_stopping = EarlyStopping()

    trainer = Trainer(
        model,
        optimizer,
        scheduler,
        criterion,
        early_stopping,
        train_loader,
        test_loader,
        device,
    )

    loss_curves = LossCurves()
    model_saver = ModelSaver(latent_dim=latent_dim)
    trainer.add_hooks(HookType.POST_EPOCH, model_saver, loss_curves)
    trainer.add_hooks(HookType.EARLY_STOPPING, model_saver)

    trainer.train(epochs=epochs)
    loss_curves.plot_losses(f"_{latent_dim}")


if __name__ == "__main__":
    Fire(main)
