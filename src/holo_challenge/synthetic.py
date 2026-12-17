"""Procedural interference and Poisson counts, not a calibrated TEM simulator."""

import numpy as np


def simulate(seed=0, *, counts=30.0, visibility=0.35, pairs=16, size=128):
    if counts <= 0 or not 0 <= visibility <= 1 or pairs < 1 or size != 128:
        raise ValueError(
            "Positive counts/pairs, visibility in [0,1], and size=128 required"
        )
    rng = np.random.default_rng(seed)
    y, x = np.indices((size, size)) / size
    # All realizations of one scene must stay in one evaluation split.
    phase = (0.25 + 0.15 * rng.random()) * np.sin(
        2 * np.pi * x + rng.uniform(-0.3, 0.3)
    )
    phase += 0.12 * np.sin(2 * np.pi * y) * np.cos(2 * np.pi * x)
    background = 0.12 * np.cos(2 * np.pi * y) + 0.07 * np.sin(2 * np.pi * x)
    carrier = 2 * np.pi * 28 * x
    oi = counts * (1 + visibility * np.cos(carrier + background + phase))
    ri = counts * (1 + visibility * np.cos(carrier + background))
    objects = rng.poisson(oi, size=(pairs, size, size)).astype(np.float32)
    references = rng.poisson(ri, size=(pairs, size, size)).astype(np.float32)
    return objects, references, phase
