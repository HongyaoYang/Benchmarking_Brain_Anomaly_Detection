"""Minimal epsilon-InfoNCE compatibility loss for the contrastive-cDDPM code.

The objective follows Eq. (7) in Patricio et al. (arXiv:2406.00772v3).
Its two-view mask and denominator follow the reference implementation by the
same first author, available at:
https://github.com/EIDOSLAB/unbiased-contrastive-learning/blob/master/contrastive/losses.py

This file supplies a module imported by the released contrastive-cDDPM source
but absent from that repository snapshot. The implementation is expressed here
as a minimal compatibility module for this reproduction.
"""
import math

import torch
from torch import nn


class EpsInfoNCE(nn.Module):
    """Epsilon-margin InfoNCE for [batch, views, feature] tensors."""

    def __init__(
        self,
        temperature=0.07,
        contrast_mode="all",
        base_temperature=0.07,
        epsilon=0.0,
    ):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if base_temperature <= 0:
            raise ValueError("base_temperature must be positive")
        if epsilon < 0:
            raise ValueError("epsilon must be non-negative")
        self.temperature = float(temperature)
        self.contrast_mode = contrast_mode
        self.base_temperature = float(base_temperature)
        self.omega = math.exp(-float(epsilon))

    def forward(self, features, labels=None, mask=None):
        if labels is not None and mask is not None:
            raise ValueError("Cannot define both labels and mask")
        if features.ndim < 3:
            raise ValueError("features must have shape [batch, views, ...]")
        if features.ndim > 3:
            features = features.reshape(features.shape[0], features.shape[1], -1)

        batch_size, view_count = features.shape[:2]
        device = features.device
        dtype = features.dtype

        if mask is None:
            if labels is None:
                mask = torch.eye(batch_size, device=device, dtype=dtype)
            else:
                labels = labels.contiguous().view(-1, 1)
                if labels.shape[0] != batch_size:
                    raise ValueError("Number of labels does not match batch size")
                mask = (labels == labels.T).to(device=device, dtype=dtype)
        else:
            mask = mask.to(device=device, dtype=dtype)
            if tuple(mask.shape) != (batch_size, batch_size):
                raise ValueError("mask must have shape [batch, batch]")

        contrast = torch.cat(torch.unbind(features, dim=1), dim=0)
        if self.contrast_mode == "one":
            anchors = features[:, 0]
            anchor_count = 1
        elif self.contrast_mode == "all":
            anchors = contrast
            anchor_count = view_count
        else:
            raise ValueError("Unknown contrast_mode: {}".format(self.contrast_mode))

        logits = torch.matmul(anchors, contrast.T) / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()

        tiled_mask = mask.repeat(anchor_count, view_count)
        logits_mask = torch.ones_like(tiled_mask)
        self_indices = torch.arange(batch_size * anchor_count, device=device)
        logits_mask.scatter_(1, self_indices.view(-1, 1), 0)
        tiled_mask = tiled_mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        positive_exp = exp_logits * tiled_mask
        negative_sum = (exp_logits * (1 - tiled_mask) * logits_mask).sum(
            dim=1, keepdim=True
        )
        denominator = self.omega * positive_exp + negative_sum
        log_prob = logits - torch.log(denominator + 1e-6)

        positive_count = tiled_mask.sum(dim=1, keepdim=True).clamp_min(1)
        mean_log_prob_positive = (tiled_mask * log_prob).sum(
            dim=1, keepdim=True
        ) / positive_count
        loss = -(self.temperature / self.base_temperature) * mean_log_prob_positive
        return loss.view(anchor_count, batch_size).mean()
