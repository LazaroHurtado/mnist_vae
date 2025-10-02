import torch.nn as nn


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, norm=True):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        if norm:
            self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        if norm:
            self.bn2 = nn.BatchNorm2d(out_channels)

        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, stride=stride, bias=False
                ),
            )
            if norm:
                self.bn3 = nn.BatchNorm2d(out_channels)
        self.norm = norm

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        if self.norm:
            out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        if self.norm:
            out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)
            if self.norm:
                identity = self.bn3(identity)

        out += identity
        out = self.relu(out)
        return out
