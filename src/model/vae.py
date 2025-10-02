import torch
import torch.nn as nn
from .basic_block import BasicBlock


def make_layer(in_channels, out_channels, blocks, stride, norm=True):
    layers = []
    layers.append(BasicBlock(in_channels, out_channels, stride, norm=norm))
    for _ in range(1, blocks):
        layers.append(BasicBlock(out_channels, out_channels, norm=norm))
    return nn.Sequential(*layers)


class Encoder(nn.Module):
    def __init__(self, in_channels=1, out_dim=128, conv_blocks=1):
        super().__init__()

        layer1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=2, padding=1),
            # nn.AdaptiveAvgPool2d((16, 16)),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )  # halves image size

        self.conv = nn.Sequential(
            layer1,
            make_layer(64, 64, conv_blocks, stride=1),  # keeps image size
            make_layer(64, 128, conv_blocks, stride=2),  # halves image size
            make_layer(128, 256, conv_blocks, stride=2),  # halves image size
        )
        self.fc = nn.Sequential(
            nn.Flatten(), nn.Linear(256 * 4 * 4, out_dim)
        )  # linear layer

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


class Decoder(nn.Module):
    def __init__(self, out_channels=1, in_dim=128, conv_blocks=1):
        super().__init__()
        self.in_dim = in_dim

        self.fc = nn.Linear(in_dim, 256 * 4 * 4)  # linear layer

        self.upsampler = nn.Sequential(
            self._make_upsample_layer(
                256, 128, conv_blocks=conv_blocks
            ),  # doubles image size
            self._make_upsample_layer(
                128, 64, conv_blocks=conv_blocks
            ),  # doubles image size
            make_layer(64, 64, conv_blocks, stride=1, norm=False),  # keeps image size
            self._make_upsample_layer(
                64, 64, conv_blocks=conv_blocks
            ),  # doubles image size
        )
        self.head = nn.Conv2d(64, out_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = self.fc(x)
        x = x.reshape(-1, 256, 4, 4)

        x = self.upsampler(x)
        x = self.head(x)

        return x

    def _make_upsample_layer(
        self, in_channels, out_channels, scale_factor=2, size=None, conv_blocks=1
    ):
        conv_block_layers = []
        for _ in range(conv_blocks):
            conv_block_layers.append(BasicBlock(out_channels, out_channels, norm=False))

        return nn.Sequential(
            nn.Upsample(size=size, scale_factor=scale_factor, mode="nearest"),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            *conv_block_layers,
        )


class VAE(nn.Module):
    def __init__(self, in_channels, latent_dim=64, hidden_size=128, conv_blocks=1):
        super().__init__()

        self.encoder = Encoder(
            in_channels=in_channels, out_dim=hidden_size, conv_blocks=conv_blocks
        )
        self.fc_mu = nn.Linear(hidden_size, latent_dim)
        self.fc_logvar = nn.Linear(hidden_size, latent_dim)
        self.decoder = Decoder(
            out_channels=in_channels, in_dim=latent_dim, conv_blocks=conv_blocks
        )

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
