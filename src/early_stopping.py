class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.01):
        self.patience = patience
        self.min_delta = min_delta

        self.counter = 0
        self.min_val_loss = float("inf")

    def __call__(self, val_loss, **kwargs):
        if val_loss < self.min_val_loss:
            self.min_val_loss = val_loss
            self.counter = 0
        elif val_loss > (self.min_val_loss + self.min_delta):
            self.counter += 1

        if self.counter >= self.patience:
            return True
        return False
