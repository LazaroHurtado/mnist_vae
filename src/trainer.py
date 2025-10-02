import torch
from tqdm import tqdm
from torchmetrics import MeanMetric
from enum import Enum
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from criterion import Criterion


class HookType(Enum):
    POST_EPOCH = "post_epoch"


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler: LRScheduler,
        criterion: Criterion,
        train_loader: DataLoader,
        test_loader: DataLoader,
        device: torch.device,
    ):
        self.model = model.to(device)

        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion

        self.train_loader = train_loader
        self.test_loader = test_loader

        self.device = device
        self.hooks = {}

    def train(self, epochs):
        val_loss = None

        pbar = tqdm(range(epochs), desc="Training Progress")
        for epoch in pbar:
            train_loss, recon_loss, kl_loss = self._train(epoch)
            val_loss = self._evaluate(epoch)
            pbar.set_postfix(
                {
                    "Train Loss": train_loss,
                    "Val Loss": val_loss,
                    "LR": self._get_learning_rate(),
                    "Recon Loss": recon_loss,
                    "KL Loss": kl_loss,
                }
            )

            self.scheduler.step()
            self._trigger_hooks(
                HookType.POST_EPOCH,
                epoch=epoch + 1,
                model=self.model,
                train_loss=train_loss,
                recon_loss=recon_loss,
                kl_loss=kl_loss,
                val_loss=val_loss,
            )

        return val_loss

    def add_hooks(self, hook_type, *hook_fns):
        if hook_type not in self.hooks:
            self.hooks[hook_type] = []
        self.hooks[hook_type].extend(hook_fns)

    def _train(self, epoch):
        self.model.train()

        loss_metric = MeanMetric().to(self.device)
        recon_metric = MeanMetric().to(self.device)
        kl_metric = MeanMetric().to(self.device)
        for images, _ in self.train_loader:
            images = images.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()
            outputs, means, log_vars = self.model(images)

            loss, recon, kl = self.criterion(
                outputs, means, log_vars, images, epoch=epoch
            )
            loss.backward()

            self.optimizer.step()
            loss_metric.update(loss)
            recon_metric.update(recon)
            kl_metric.update(kl)

        avg_loss = loss_metric.compute().item()
        avg_recon = recon_metric.compute().item()
        avg_kl = kl_metric.compute().item()

        return avg_loss, avg_recon, avg_kl

    def _evaluate(self, epoch):
        self.model.eval()

        test_loss_metric = MeanMetric().to(self.device)
        with torch.no_grad():
            for images, _ in self.test_loader:
                images = images.to(self.device, non_blocking=True)
                outputs, means, log_vars = self.model(images)

                loss, _, _ = self.criterion(
                    outputs, means, log_vars, images, epoch=epoch
                )
                test_loss_metric.update(loss)

        avg_loss = test_loss_metric.compute().item()

        return avg_loss

    def _get_learning_rate(self):
        return self.optimizer.param_groups[0]["lr"]

    def _trigger_hooks(self, hook_type, **kwargs):
        if hook_type not in self.hooks:
            return

        for hook in self.hooks[hook_type]:
            hook(**kwargs)
