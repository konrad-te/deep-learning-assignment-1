"""
Defines the CNN model
"""

import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):

    def __init__(self):
        super().__init__()

        # conv layers
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=16,
            kernel_size=3,
            padding=1
        )

        self.bn1 = nn.BatchNorm2d(16)

        self.conv2 = nn.Conv2d(
            in_channels=16,
            out_channels=32,
            kernel_size=3,
            padding=1
        )

        self.bn2 = nn.BatchNorm2d(32)

        # pooling layer
        self.pool = nn.MaxPool2d(2, 2)

        # dropout
        self.dropout = nn.Dropout(0.3)

        # fully connected layers
        self.fc1 = nn.Linear(32 * 7 * 7, 128)

        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):

        # first conv block
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool(x)

        # second conv block
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool(x)

        # flatten
        x = x.view(x.size(0), -1)

        # fully connected
        x = F.relu(self.fc1(x))

        # dropout regularization
        x = self.dropout(x)

        x = self.fc2(x)

        return x