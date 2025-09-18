import matplotlib.pyplot as plt


class LossCurves:
    def __init__(self):
        self.train_losses = []
        self.val_losses = []

    def __call__(self, train_loss, val_loss, **kwargs):
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)

    def plot_losses(self, img_suffix=""):
        plt.figure(figsize=(10, 5))

        plt.title("Training and Validation Loss Curves")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")

        # Skip the first two epochs for better visualization
        plt.plot(self.train_losses[2:], label="Train Loss")
        plt.plot(self.val_losses[2:], label="Validation Loss")

        plt.legend()
        plt.grid(True)
        plt.savefig(f"loss_curves{img_suffix}.png")
        plt.close()

        plt.show()
