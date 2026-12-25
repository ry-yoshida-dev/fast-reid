"""Tests for the input checks of the focal loss."""

import pytest
import torch

from fast_reid.fastreid.modeling.losses import focal_loss


def test_focal_loss_names_both_devices_when_they_differ() -> None:
    scores = torch.empty(2, 3, device="meta")
    targets = torch.tensor([0, 1])

    with pytest.raises(ValueError, match="Got: meta and cpu"):
        focal_loss(scores, targets, alpha=0.5)
