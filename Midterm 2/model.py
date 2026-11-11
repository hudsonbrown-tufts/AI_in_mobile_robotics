"""The finger-counting CNN, PyTorch version (laptop: training). finger_net.py is the same network in numpy.

    input  3 x 64 x 64 colour image of the white paper (the box)
    conv1  3 -> 16 filters, 5 x 5, ReLU, max-pool 2   -> 16 x 32 x 32   edges: finger vs paper
    conv2 16 -> 32 filters, 3 x 3, ReLU, max-pool 2   -> 32 x 16 x 16   finger shapes
    conv3 32 -> 64 filters, 3 x 3, ReLU, max-pool 2   -> 64 x  8 x  8   whole-hand layouts
    flatten -> dropout -> linear 4096 -> 6            -> one score per answer: 0..5 fingers (0 = fist)

Padding keeps each convolution the same size; each pool halves it. Trained
with cross-entropy loss (a classification: which of the 6 answers).
"""

import torch
from torch import nn

import config


class FingerCNN(nn.Module):
    def __init__(self, n_classes=len(config.CLASSES)):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.drop = nn.Dropout(0.3)                    # training only: forget 30% of the features at random
        side = config.IMG_SIZE // 8                     # three pools: 64 -> 32 -> 16 -> 8
        self.fc = nn.Linear(64 * side * side, n_classes)

    def forward(self, x):                               # x: (batch, 3, 64, 64)
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = self.pool(torch.relu(self.conv3(x)))
        return self.fc(self.drop(torch.flatten(x, 1)))  # 6 scores (softmax gives probabilities)


if __name__ == "__main__":
    m = FingerCNN()
    print(m)
    print("weights:", sum(p.numel() for p in m.parameters()))
    print("output shape:", tuple(m(torch.zeros(1, 3, config.IMG_SIZE, config.IMG_SIZE)).shape))
