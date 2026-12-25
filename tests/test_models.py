"""Tests that the bundled MOT17 configs build models that extract features."""

from pathlib import Path

import pytest
import torch

from fast_reid import CONFIG_ROOT
from fast_reid.fastreid.config import get_cfg
from fast_reid.fastreid.modeling import build_model

CONFIG_PATHS = sorted((CONFIG_ROOT / "MOT17").glob("*.yml"))


@pytest.mark.parametrize("path", CONFIG_PATHS, ids=lambda path: path.stem)
def test_config_builds_a_model_that_extracts_features(path: Path) -> None:
    cfg = get_cfg()
    cfg.merge_from_file(str(path))
    cfg.merge_from_list(["MODEL.BACKBONE.PRETRAIN", False, "MODEL.DEVICE", "cpu"])
    model = build_model(cfg).eval()

    with torch.no_grad():
        features = model(torch.rand(2, 3, 128, 64) * 255)

    assert features.shape[0] == 2
    assert features.ndim == 2
    assert torch.isfinite(features).all()
