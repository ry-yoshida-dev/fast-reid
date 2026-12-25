"""
@author:  liaoxingyu
@contact: sherlockliao01@gmail.com
"""

from .build import REID_HEADS_REGISTRY, build_heads
from .clas_head import ClasHead

# import all the meta_arch, so they will be registered
from .embedding_head import EmbeddingHead

__all__ = [
    "REID_HEADS_REGISTRY",
    "ClasHead",
    "EmbeddingHead",
    "build_heads",
]
