
import torch
import torch.nn as nn


class EVAFTemporalConsistency(nn.Module):
    """
    Learns feature consistency between consecutive video frames.

    Input:
        features: [batch, time, feature_dimension]

    Output:
        consistency_embedding: [batch, embedding_dimension]
    """

    def __init__(
        self,
        feature_dim=576,
        hidden_dim=128,
        dropout=0.25
    ):
        super().__init__()

        self.difference_encoder = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU()
        )

        self.temporal_attention = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(self, features):

        if features.ndim != 3:
            raise ValueError(
                "Expected features with shape [B,T,F]"
            )

        if features.size(1) < 2:
            raise ValueError(
                "At least two frames are required."
            )

        previous = features[:, :-1, :]
        following = features[:, 1:, :]

        difference = following - previous
        absolute_difference = torch.abs(difference)

        pair_features = torch.cat(
            [difference, absolute_difference],
            dim=-1
        )

        encoded = self.difference_encoder(pair_features)

        weights = torch.softmax(
            self.temporal_attention(encoded),
            dim=1
        )

        consistency = torch.sum(
            encoded * weights,
            dim=1
        )

        return self.output_norm(consistency)
