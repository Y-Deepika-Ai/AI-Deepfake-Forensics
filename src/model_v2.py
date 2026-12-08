"""EVAF-Net v2: EVAF-TC plus CNIC identity calibration branch."""
from __future__ import annotations

import torch
import torch.nn as nn

from .model import TemporalDeepfakeModel
from .cnic import CNICIdentityBranch


class EVAFNetV2(nn.Module):
    """Wraps the existing EVAF-TC model without changing its learned modules.

    Input video tensor follows the existing pipeline: [B,8,3,160,160].
    CNIC inputs are cached per video and aligned to the same eight sampled frames.
    """

    def __init__(self, identity_dim: int = 512, nuisance_dim: int = 19):
        super().__init__()
        self.evaf_tc = TemporalDeepfakeModel()
        self.cnic = CNICIdentityBranch(identity_dim, nuisance_dim)
        self.cnic_classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, 2),
        )
        self.fusion_gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, videos: torch.Tensor,
                identity_embeddings: torch.Tensor,
                nuisance_features: torch.Tensor,
                pair_reliability: torch.Tensor,
                return_evidence: bool = False):
        base_logits = self.evaf_tc(videos)
        cnic_output = self.cnic(
            identity_embeddings, nuisance_features, pair_reliability
        )
        cnic_logits = self.cnic_classifier(cnic_output["representation"])
        gate = torch.sigmoid(self.fusion_gate)
        logits = base_logits + gate * cnic_logits

        if not return_evidence:
            return logits
        return {
            "logits": logits,
            "base_logits": base_logits,
            "cnic_logits": cnic_logits,
            "fusion_gate": gate.detach(),
            **cnic_output,
        }


def load_evaf_tc_weights(model: EVAFNetV2, checkpoint_path: str,
                         map_location: str | torch.device = "cpu",
                         strict: bool = True) -> None:
    """Load the existing EVAF-TC checkpoint into the wrapped base model."""
    checkpoint = torch.load(
        checkpoint_path, map_location=map_location, weights_only=False
    )
    state = checkpoint.get("model_state_dict", checkpoint)
    # Support checkpoints saved from either TemporalDeepfakeModel or EVAFNetV2.
    if any(key.startswith("evaf_tc.") for key in state):
        state = {key.removeprefix("evaf_tc."): value for key, value in state.items()
                 if key.startswith("evaf_tc.")}
    model.evaf_tc.load_state_dict(state, strict=strict)
