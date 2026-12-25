"""Meta-architectures for inference (Baseline, MGN)."""

from .baseline import Baseline
from .build import META_ARCH_REGISTRY, build_model
from .mgn import MGN

__all__ = [
    "META_ARCH_REGISTRY",
    "MGN",
    "Baseline",
    "build_model",
]
