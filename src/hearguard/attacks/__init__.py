"""In-silico adversarial attacks on AAD decoders (research stress tests only).

All perturbations are band-limited and projected to an exact target
perturbation-to-signal ratio (PSR). No hardware, physical-stimulation or
real-device code exists here; see `docs/threat_model.md` and `docs/dual_use.md`.
"""

from .objectives import classifier_flip_objective, trf_margin_objective
from .pgd import (
    AttackBudget,
    make_band_limiter,
    matched_random_noise,
    pgd_attack,
    universal_perturbation,
)
from .poisoning import poison_envelopes, poison_labels

__all__ = [
    "AttackBudget",
    "classifier_flip_objective",
    "make_band_limiter",
    "matched_random_noise",
    "pgd_attack",
    "trf_margin_objective",
    "universal_perturbation",
    "poison_envelopes",
    "poison_labels",
]
