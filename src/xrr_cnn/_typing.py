"""Shared type aliases."""

from typing import TypeAlias

import numpy as np

# Anything accepted by ``np.random.default_rng``; pass a Generator to share one random stream
SeedLike: TypeAlias = int | np.random.Generator | None
