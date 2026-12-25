"""Tests for checkpoints, file copies, and registries."""

from pathlib import Path

import pytest
import torch
from torch import nn

from fast_reid.fastreid.utils.checkpoint import Checkpointer
from fast_reid.fastreid.utils.file_io import PathManager
from fast_reid.fastreid.utils.registry import Registry


def test_checkpoint_round_trip_restores_the_weights(tmp_path: Path) -> None:
    saved = nn.Linear(2, 2)
    loaded = nn.Linear(2, 2)

    Checkpointer(saved, str(tmp_path)).save("model")
    Checkpointer(loaded, str(tmp_path)).resume_or_load("", resume=True)

    assert torch.equal(loaded.weight, saved.weight)


def test_checkpoint_with_a_non_tensor_weight_is_a_type_error(tmp_path: Path) -> None:
    path = tmp_path / "broken.pth"
    torch.save({"model": {"weight": "text"}}, path)

    with pytest.raises(TypeError, match="Unsupported type found in checkpoint"):
        Checkpointer(nn.Linear(2, 2)).load(str(path))


def test_copy_reports_a_missing_source_as_failure(tmp_path: Path) -> None:
    source = tmp_path / "source.txt"
    target = tmp_path / "target.txt"

    assert not PathManager.copy(str(source), str(target))
    source.write_text("content")
    assert PathManager.copy(str(source), str(target))
    assert target.read_text() == "content"


def test_registry_names_the_missing_object() -> None:
    registry = Registry("BACKBONE")
    registry.register(dict)

    assert registry.get("dict") is dict
    with pytest.raises(KeyError, match="No object named 'x' found in 'BACKBONE'"):
        registry.get("x")
