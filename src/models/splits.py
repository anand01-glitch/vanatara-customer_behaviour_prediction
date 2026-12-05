"""Stratified 70/15/15 split shared by every model so comparisons are fair."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split


def stratified_split(y, train: float, val: float, test: float, seed: int):
    """Return integer index arrays (train, val, test), stratified on ``y``."""
    if abs(train + val + test - 1.0) > 1e-6:
        raise ValueError("split fractions must sum to 1")
    idx = np.arange(len(y))
    idx_train, idx_rest = train_test_split(idx, train_size=train, stratify=y, random_state=seed)
    rel_val = val / (val + test)
    idx_val, idx_test = train_test_split(
        idx_rest, train_size=rel_val, stratify=np.asarray(y)[idx_rest], random_state=seed
    )
    return idx_train, idx_val, idx_test
