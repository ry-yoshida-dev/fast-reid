"""Tests for the config node and the ``configurable`` decorator."""

from collections.abc import Callable

import pytest

from fast_reid.fastreid.config import (
    CfgNode,
    configurable,
    global_cfg,
    set_global_cfg,
)


@configurable(from_config=lambda cfg: {"width": cfg.WIDTH})
def area(width: int, height: int = 2) -> int:
    return width * height


def test_configurable_accepts_a_config_or_plain_arguments() -> None:
    cfg = CfgNode({"WIDTH": 3})

    assert area(cfg) == 6
    assert area(cfg=cfg) == 6
    assert area(cfg, height=5) == 15
    assert area(4, 5) == 20
    assert area(width=4) == 8


def without_arguments() -> dict[str, int]:
    return {}


def with_another_name(config: CfgNode) -> dict[str, int]:
    return {"width": config.WIDTH}


@pytest.mark.parametrize("from_config", [without_arguments, with_another_name])
def test_configurable_rejects_from_config_without_cfg(
    from_config: Callable[..., dict[str, int]],
) -> None:
    decorated = configurable(from_config=from_config)(lambda: None)

    with pytest.raises(TypeError, match="must take 'cfg' as the first argument"):
        decorated(CfgNode())


def test_set_global_cfg_updates_the_shared_object() -> None:
    original = global_cfg.clone()
    try:
        set_global_cfg(CfgNode({"KEY": 1}))
        assert dict(global_cfg) == {"KEY": 1}
    finally:
        set_global_cfg(original)


def test_base_key_is_only_allowed_in_files() -> None:
    with pytest.raises(AssertionError, match="'_BASE_' can only be used in files"):
        CfgNode().merge_from_list(["_BASE_", "x.yml"])
