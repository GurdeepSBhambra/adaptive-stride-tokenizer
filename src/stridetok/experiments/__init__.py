import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .classification import DatasetTestSuite
    from .datasets import AGNewsDataset, GenomicBenchmarksDataset, StringInAHaystackDataset
    from .models import (
        SequenceClassificationLoss,
        SequenceClassifier,
        SequenceClassifierWithLoss,
        SequenceClassifierWrapper
    )
    from .resources import TrainingResourceBenchmark
    from .utils import ChainedScheduler, Scheduler, CharTokenizer
    from .visualization import TokenizationTest


__all__ = [
    "Scheduler",
    "ChainedScheduler",
    "CharTokenizer",
    "StringInAHaystackDataset",
    "AGNewsDataset",
    "GenomicBenchmarksDataset",
    "DatasetTestSuite",
    "SequenceClassifier",
    "SequenceClassificationLoss",
    "SequenceClassifierWithLoss",
    "SequenceClassifierWrapper",
    "TokenizationTest",
    "TrainingResourceBenchmark"
]

_EXPORTS = {
    "Scheduler": ".utils",
    "ChainedScheduler": ".utils",
    "CharTokenizer": ".utils",
    "StringInAHaystackDataset": ".datasets",
    "AGNewsDataset": ".datasets",
    "GenomicBenchmarksDataset": ".datasets",
    "SequenceClassifier": ".models",
    "SequenceClassificationLoss": ".models",
    "SequenceClassifierWithLoss": ".models",
    "SequenceClassifierWrapper": ".models",
    "DatasetTestSuite": ".classification",
    "TokenizationTest": ".visualization",
    "TrainingResourceBenchmark": ".resources"
}


def __getattr__(name: str):
    if name in _EXPORTS:
        module = importlib.import_module(_EXPORTS[name], package=__name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
