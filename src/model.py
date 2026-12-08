
import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small

from .evaf_tc import EVAFTemporalConsistency
from .feature_fusion import EVAFFeatureFusion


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

        # Original classifier: preserved for checkpoint compatibility.
        self.classifier = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(128, 2)
        )

        # New EVAF-TC consistency branch.
        self.evaf_tc = EVAFTemporalConsistency(
            feature_dim=576,
            hidden_dim=128
        )

        # New feature fusion.
        self.feature_fusion = EVAFFeatureFusion()

    def forward(self, videos):

        if videos.ndim != 5:
            raise ValueError(
                "Input must have shape [B,T,C,H,W]"
            )

        batch_size, time_steps, channels, height, width = (
            videos.shape
        )

        if time_steps < 2:
            raise ValueError(
                "At least two frames are required."
            )

        # Extract visual features.
        x = videos.reshape(
            batch_size * time_steps,
            channels,
            height,
            width
        )

        x = self.cnn(x)
        x = self.pool(x)
        x = x.flatten(1)

        features = x.reshape(
            batch_size,
            time_steps,
            576
        )

        # Existing BiGRU.
        temporal_features, _ = self.temporal(features)

        # Existing temporal attention.
        attention_weights = torch.softmax(
            self.attention(temporal_features),
            dim=1
        )

        attended_features = torch.sum(
            temporal_features * attention_weights,
            dim=1
        )

        # Existing classifier.
        original_logits = self.classifier(
            attended_features
        )

        # New temporal consistency analysis.
        consistency_features = self.evaf_tc(
            features
        )

        # Fuse original and consistency predictions.
        final_logits = self.feature_fusion(
            original_logits,
            consistency_features
        )

        return final_logits
