import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small


class TemporalDeepfakeModel(nn.Module):

    def __init__(self):
        super().__init__()

        backbone = mobilenet_v3_small(weights=None)

        self.cnn = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.temporal = nn.GRU(
            input_size=576,
            hidden_size=256,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.attention = nn.Sequential(
            nn.Linear(512, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

        self.classifier = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(128, 2)
        )

    def forward(self, videos):

        batch_size, time_steps, channels, height, width = videos.shape

        x = videos.reshape(
            batch_size * time_steps,
            channels,
            height,
            width
        )

        x = self.cnn(x)
        x = self.pool(x)
        x = x.flatten(1)

        x = x.reshape(batch_size, time_steps, 576)

        x, _ = self.temporal(x)

        attention_weights = torch.softmax(
            self.attention(x),
            dim=1
        )

        x = torch.sum(x * attention_weights, dim=1)

        return self.classifier(x)
