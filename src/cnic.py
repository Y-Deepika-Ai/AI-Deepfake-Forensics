"""CNIC: Counterfactual Nuisance-calibrated Identity Consistency.

This module estimates the identity drift expected from ordinary pose, image-quality,
and landmark changes. The unexplained residual is then reliability-weighted and
encoded for video-level fusion.

The module does NOT assume that every deepfake changes identity. It learns from
training data whether calibrated residuals provide useful evidence.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNICIdentityBranch(nn.Module):
    """Identity drift calibration and reliability-aware temporal aggregation.

    Args:
        identity_dim: Face-recognition embedding dimension (InsightFace ArcFace: 512).
        nuisance_dim: 19 values per adjacent frame pair:
            pose delta (3), quality at both frames (6), landmark delta (10).
        hidden_dim: Output representation dimension.
    """

    def __init__(self, identity_dim: int = 512, nuisance_dim: int = 19,
                 hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.identity_dim = identity_dim
        self.nuisance_dim = nuisance_dim

        self.expected_drift = nn.Sequential(
            nn.Linear(nuisance_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Softplus(),
        )
        self.residual_encoder = nn.Sequential(
            nn.Linear(nuisance_dim + 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.attention = nn.Linear(hidden_dim, 1)
        self.output_norm = nn.LayerNorm(hidden_dim)

    @staticmethod
    def observed_drift(identity_embeddings: torch.Tensor) -> torch.Tensor:
        identity_embeddings = F.normalize(identity_embeddings, p=2, dim=-1, eps=1e-8)
        return 1.0 - F.cosine_similarity(
            identity_embeddings[:, :-1], identity_embeddings[:, 1:], dim=-1
        )

    def forward(self, identity_embeddings: torch.Tensor,
                nuisance_features: torch.Tensor,
                pair_reliability: torch.Tensor) -> dict[str, torch.Tensor]:
        if identity_embeddings.ndim != 3:
            raise ValueError("identity_embeddings must be [B,T,512]")
        if nuisance_features.ndim != 3 or nuisance_features.shape[-1] != self.nuisance_dim:
            raise ValueError(f"nuisance_features must be [B,T-1,{self.nuisance_dim}]")
        if pair_reliability.ndim == 3 and pair_reliability.shape[-1] == 1:
            pair_reliability = pair_reliability.squeeze(-1)
        if pair_reliability.shape != nuisance_features.shape[:2]:
            raise ValueError("pair_reliability must be [B,T-1]")

        observed = self.observed_drift(identity_embeddings)
        expected = self.expected_drift(nuisance_features).squeeze(-1)
        residual = observed - expected
        reliability = pair_reliability.clamp(0.0, 1.0)

        pair_input = torch.cat(
            [nuisance_features, observed.unsqueeze(-1),
             expected.unsqueeze(-1), residual.unsqueeze(-1),
             reliability.unsqueeze(-1)], dim=-1
        )
        encoded = self.residual_encoder(pair_input)
        # Log reliability suppresses invalid/missing/low-quality face pairs.
        scores = self.attention(encoded).squeeze(-1)
        scores = scores + torch.log(reliability.clamp_min(1e-6))
        weights = torch.softmax(scores, dim=1)
        weights = weights * (reliability > 0).to(weights.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        representation = self.output_norm(torch.sum(encoded * weights.unsqueeze(-1), dim=1))

        return {
            "representation": representation,
            "observed_drift": observed,
            "expected_drift": expected,
            "identity_residual": residual,
            "pair_reliability": reliability,
            "attention": weights,
        }

    @staticmethod
    def calibration_loss(output: dict[str, torch.Tensor],
                         real_pair_mask: torch.Tensor) -> torch.Tensor:
        """Fit expected drift using genuine training pairs only.

        real_pair_mask is True for pairs from REAL videos with valid face detections.
        Do not pass validation/test samples into optimizer updates.
        """
        mask = real_pair_mask.bool() & (output["pair_reliability"] > 0)
        if not torch.any(mask):
            return output["expected_drift"].sum() * 0.0
        return F.smooth_l1_loss(
            output["expected_drift"][mask],
            output["observed_drift"].detach()[mask]
        )
