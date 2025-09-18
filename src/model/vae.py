import torch
import torch.nn as nn
from .basic_block import BasicBlock


def make_layer(in_channels, out_channels, blocks, stride):
    layers = []
    layers.append(BasicBlock(in_channels, out_channels, stride))
    for _ in range(1, blocks):
        layers.append(BasicBlock(out_channels, out_channels))
    return nn.Sequential(*layers)


class Encoder(nn.Module):
    def __init__(self, in_channels=1, out_dim=128):
        super().__init__()

        layer1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )  # 28x28 -> 14x14

        self.conv = nn.Sequential(
            layer1,
            make_layer(64, 64, 2, stride=1),  # 14x14 -> 14x14
            make_layer(64, 128, 2, stride=2),  # 14x14 -> 7x7
            make_layer(128, 256, 2, stride=2),  # 7x7 -> 4x4
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(256 * 4 * 4, out_dim))

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


class Decoder(nn.Module):
    def __init__(self, out_channels=1, in_dim=128):
        super().__init__()
        self.in_dim = in_dim

        self.fc = nn.Linear(in_dim, 256 * 4 * 4)

        self.upsampler = nn.Sequential(
            self._make_upsample_layer(
                256, 256, kernel_size=3, stride=2, padding=1
            ),  # 4x4 -> 7x7
            self._make_upsample_layer(256, 128),  # 7x7 -> 14x14
            self._make_upsample_layer(128, 64),  # 14x14 -> 28x28
        )
        # 28x28 -> 28x28
        self.linear_conv = nn.Sequential(
            nn.ConvTranspose2d(64, 64, kernel_size=1, stride=1),
            BasicBlock(64, 64),
            nn.Conv2d(64, out_channels, kernel_size=7, stride=1, padding=3),
        )

    def forward(self, x):
        x = self.fc(x)
        x = x.reshape(-1, 256, 4, 4)

        x = self.upsampler(x)
        x = self.linear_conv(x)

        return x

    def _make_upsample_layer(
        self, in_channels, out_channels, kernel_size=2, stride=2, padding=0
    ):
        return nn.Sequential(
            nn.ConvTranspose2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
            ),
            BasicBlock(out_channels, out_channels),
            BasicBlock(out_channels, out_channels),
        )


class VAE(nn.Module):
    def __init__(self, latent_dim=64, hidden_size=128):
        super().__init__()

        self.encoder = Encoder(in_channels=1, out_dim=hidden_size)
        self.fc_mu = nn.Linear(hidden_size, latent_dim)
        self.fc_logvar = nn.Linear(hidden_size, latent_dim)
        self.decoder = Decoder(out_channels=1, in_dim=latent_dim)

    def forward(self, x):
        x = self.encoder(x)

        means = self.fc_mu(x)
        log_vars = self.fc_logvar(x)
        z = self._reparameterize(means, log_vars)

        x = self.decoder(z)
        return x, means, log_vars

    def _reparameterize(self, means, log_vars):
        std = torch.exp(0.5 * log_vars)
        eps = torch.randn_like(std)
        return means + eps * std
