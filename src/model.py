import torch
import torch.nn as nn

from .config import KERNAL_SIZE, STRIDE, PADDING

class DamageDetectionModel(nn.Module):

    def __init__(self, in_features, hidden_shape, out_label, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(
                in_channels=in_features,
                out_channels=hidden_shape,
                kernel_size=KERNAL_SIZE,
                padding=PADDING,
                stride=STRIDE
            ),

            nn.ReLU(),

            nn.Conv2d(
                in_channels=hidden_shape,
                out_channels=hidden_shape,
                kernel_size=KERNAL_SIZE,
                padding=PADDING,
                stride=STRIDE
            ),

            nn.ReLU(),

            nn.MaxPool2d(kernel_size=KERNAL_SIZE)
        )

        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(
                in_channels=hidden_shape,
                out_channels=hidden_shape,
                kernel_size=KERNAL_SIZE,
                padding=PADDING,
                stride=STRIDE            ),

            nn.ReLU(),

            nn.Conv2d(
                in_channels=hidden_shape,
                out_channels=hidden_shape,
                kernel_size=KERNAL_SIZE,
                padding=PADDING,
                stride=STRIDE
            ),

            nn.ReLU(),

            nn.MaxPool2d(kernel_size=KERNAL_SIZE)
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),

            nn.Flatten(),

            nn.Linear(
                in_features=hidden_shape ,
                out_features=out_label
            )
        )

    def forward(self, x):
        x = self.conv_block_1(x)
        x = self.conv_block_2(x)
        x = self.classifier(x)

        return x