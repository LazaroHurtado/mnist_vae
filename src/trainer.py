import torch
from tqdm import tqdm
from torchmetrics import MeanMetric
from enum import Enum
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler


class HookType(Enum):
    POST_EPOCH = "post_epoch"
    EARLY_STOPPING = "early_stopping"


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler: LRScheduler,
        criterion: callable,
        early_stopping: callable,
        train_loader: DataLoader,
        test_loader: DataLoader,
        device: torch.device,
    ):
        self.model = model.to(device)

        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.early_stopping = early_stopping

        self.train_loader = train_loader
        self.test_loader = test_loader

        self.device = device
        self.hooks = {}

    def train(self, epochs):
        val_loss = None

        pbar = tqdm(range(epochs), desc="Training Progress")
        for epoch in pbar:
            train_loss = self._train()
            val_loss = self._evaluate()
            pbar.set_postfix({"Train Loss": train_loss, "Val Loss": val_loss})

            self.scheduler.step()
            self._trigger_hooks(
                HookType.POST_EPOCH,
                epoch=epoch + 1,
                model=self.model,
                train_loss=train_loss,
                val_loss=val_loss,
            )

            if self.early_stopping(val_loss):
                self._trigger_hooks(
                    HookType.EARLY_STOPPING,
                    epoch=epoch + 1,
                    model=self.model,
                    early_stopping=True,
                )
                break

        return val_loss

    def add_hooks(self, hook_type, *hook_fns):
        if hook_type not in self.hooks:
            self.hooks[hook_type] = []
        self.hooks[hook_type].extend(hook_fns)

    def _train(self):
        self.model.train()

        train_loss_metric = MeanMetric().to(self.device)
        for images, _ in self.train_loader:
            images = images.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()
            outputs, means, log_vars = self.model(images)

            loss = self.criterion(outputs, means, log_vars, images)
            loss.backward()

            self.optimizer.step()
            train_loss_metric.update(loss)

        avg_loss = train_loss_metric.compute().item()

        return avg_loss

    def _evaluate(self):
        self.model.eval()

        test_loss_metric = MeanMetric().to(self.device)
        with torch.no_grad():
            for images, _ in self.test_loader:
                images = images.to(self.device, non_blocking=True)
                outputs, means, log_vars = self.model(images)

                loss = self.criterion(outputs, means, log_vars, images)
                test_loss_metric.update(loss)

        avg_loss = test_loss_metric.compute().item()

        return avg_loss

    def _trigger_hooks(self, hook_type, **kwargs):
        if hook_type not in self.hooks:
            return

        for hook in self.hooks[hook_type]:
            hook(**kwargs)
