import importlib.util
import torch

if torch.version.cuda is None:
    raise RuntimeError(
        "stridetok requires a CUDA-enabled build of PyTorch"
    )

if importlib.util.find_spec("triton") is None:
    raise ImportError(
        "stridetok requires Triton preferably compatible with pytorch"
    )


from .candidates import CausalCompositeChunkTokens, ChunkCandidates
from .embeddings import EmbeddingsHead
from .gumbel import StatelessGumbelSoftmaxSTE
from .loss import AdaptiveStrideTokenizerLoss
from .pruner import ChunkBatchPruner, chunk_batch_pruner, chunk_batch_pruner_kernel
from .rng import StatelessSpatialRandomNumberGenerator
from .selectors import ChunkSelector, ChunkSelectorConv1D, ChunkSelectorMLP
from .tokenizer import AdaptiveStrideTokenizer
from .utils import resolve_activation, ActivationType

__version__ = "0.1.0"

__all__ = [
    "AdaptiveStrideTokenizer",
    "AdaptiveStrideTokenizerLoss",
    "CausalCompositeChunkTokens",
    "ChunkBatchPruner",
    "ChunkCandidates",
    "ChunkSelector",
    "ChunkSelectorConv1D",
    "ChunkSelectorMLP",
    "EmbeddingsHead",
    "StatelessGumbelSoftmaxSTE",
    "StatelessSpatialRandomNumberGenerator",
    "chunk_batch_pruner",
    "chunk_batch_pruner_kernel",
    "resolve_activation",
    "ActivationType"
]

