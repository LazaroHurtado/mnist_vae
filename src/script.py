from vae_data_loader import DatasetType
from criterion import LossType
from main import main as run_main

loss_types = [LossType.BCE, LossType.MSE, LossType.L1]
latent_dims = [16, 32, 64, 128]
conv_blocks = [1, 2, 3]
datasets = [DatasetType.MNIST, DatasetType.FASHION, DatasetType.CIFAR10]


def main():
    for loss_type in loss_types:
        for dataset in datasets:
            for latent_dim in latent_dims:
                for conv_block in conv_blocks:
                    if dataset == DatasetType.MNIST and (
                        latent_dim < 32 or conv_block < 2
                    ):
                        continue

                    hidden_size = max(128, latent_dim * 2)
                    run_main(
                        latent_dim=latent_dim,
                        hidden_size=hidden_size,
                        conv_blocks=conv_block,
                        dataset=dataset.value,
                        loss_type=loss_type.value,
                        epochs=500,
                    )


if __name__ == "__main__":
    main()
