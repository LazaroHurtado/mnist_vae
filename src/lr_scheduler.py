from torch.optim.lr_scheduler import StepLR


class WarmupStepLRScheduler(StepLR):
    def __init__(self, optimizer, warmup_epochs=7, step_size=10, gamma=0.8):
        self.current_epoch = 0
        self.warmup_epochs = warmup_epochs
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]

        super().__init__(optimizer, step_size=step_size, gamma=gamma)

    def step(self):
        self.current_epoch += 1

        if self.current_epoch <= self.warmup_epochs:
            # Linear warmup
            warmup_factor = self.current_epoch / self.warmup_epochs
            for i, group in enumerate(self.optimizer.param_groups):
                group["lr"] = self.base_lrs[i] * warmup_factor
            self._last_lr = [group["lr"] for group in self.optimizer.param_groups]
        else:
            super().step()
