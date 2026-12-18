"""Decoders and attack wrappers for HearGuard."""

from .eegnet import (
    AADMatchClassifier,
    EEGEncoder,
    EEGNet,
    EEGNetClassifier,
    EnvelopeEncoder,
    MatchMismatchEEGNet,
    TrainHistory,
)
from .trf import TRFDecoder, margin_objective, pearson

__all__ = [
    "AADMatchClassifier",
    "EEGEncoder",
    "EEGNet",
    "EEGNetClassifier",
    "EnvelopeEncoder",
    "MatchMismatchEEGNet",
    "TrainHistory",
    "TRFDecoder",
    "margin_objective",
    "pearson",
]
