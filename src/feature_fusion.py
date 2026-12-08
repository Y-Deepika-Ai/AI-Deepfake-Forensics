
import torch
import torch.nn as nn


class EVAFFeatureFusion(nn.Module):
    """
    Combines the existing temporal classifier with
    the new temporal-consistency classifier.
    """

    def __init__(self):
        super().__init__()

        self.consistency_classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, 2)
        )

        # Start with a small contribution from the new branch.
        self.fusion_gate = nn.Parameter(
            torch.tensor(-2.0)
        )

    def forward(self, original_logits, consistency_features):

        consistency_logits = self.consistency_classifier(
            consistency_features
        )

        gate = torch.sigmoid(self.fusion_gate)

        fused_logits = (
            original_logits + gate * consistency_logits
        )

        return fused_logits
