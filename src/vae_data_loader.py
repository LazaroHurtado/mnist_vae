from torchvision import datasets, transforms
from torchvision.datasets import VisionDataset
from torch.utils.data import DataLoader
from enum import Enum


class DatasetType(Enum):
    MNIST = "mnist"
    FASHION = "fashion"
    CIFAR10 = "cifar10"

    def num_channels(self):
        match self:
            case DatasetType.MNIST | DatasetType.FASHION:
                return 1
            case DatasetType.CIFAR10:
                return 3
            case _:
                raise ValueError(f"Unsupported dataset type: {self.value}")


class VAEDataLoader:
    TRANSFORMS = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Resize((32, 32)),
        ]
    )
    DATA_LOADER_CONFIG = {
        "num_workers": 8,
        "pin_memory": True,
        "prefetch_factor": 4,
        "persistent_workers": True,
    }

    def __init__(self, dataset: VisionDataset):
        self.dataset = dataset

    def get_dataloader(self, batch_size: int, train: bool = True) -> DataLoader:
        dataset = self.dataset(
            root="./data", train=train, download=True, transform=self.TRANSFORMS
        )

        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=train,
            **self.DATA_LOADER_CONFIG,
        )

    @staticmethod
    def from_dataset_type(dataset_type: DatasetType):

        match dataset_type:
            case DatasetType.MNIST:
                dataset = datasets.MNIST
            case DatasetType.FASHION:
                dataset = datasets.FashionMNIST
            case DatasetType.CIFAR10:
                dataset = datasets.CIFAR10
            case _:
                raise ValueError(f"Unsupported dataset type: {dataset_type}")

        return VAEDataLoader(dataset)
