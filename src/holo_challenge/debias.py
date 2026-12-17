"""Dose-extrapolation de-biasing for beam-damage (CPU, no training).

Beam damage accumulates with dose, so the per-frame measurement drifts roughly
linearly with frame index. Fitting measurement vs frame and extrapolating to
frame 0 recovers the ZERO-DOSE (undamaged) value. This turns the hardest failure
(precise-but-biased) from a rejected/wrong acquisition into a corrected,
trustworthy one.

Guarded so it only acts on real damage: applied only when visibility declines
AND the per-frame scatter is low enough that the linear trend is trustworthy
(otherwise fringe/noise would corrupt the fit) -- else it returns the plain mean.
"""
import numpy as np


def dose_corrected(scal, vis, vis_drop=0.05, max_scatter=0.07):
    """Return (estimate, corrected_flag).

    scal : per-frame scalar measurements (chronological)
    vis  : per-frame visibility (chronological)
    """
    scal = np.asarray(scal, float); vis = np.asarray(vis, float)
    n = len(scal); k = np.arange(n)
    vtrend = np.median(vis[n // 2:]) / (np.median(vis[:n // 2]) + 1e-9)
    scatter = float(np.std(scal, ddof=1))
    if vtrend < (1 - vis_drop) and scatter < max_scatter:
        slope, inter = np.polyfit(k, scal, 1)
        return float(inter), True            # extrapolate to zero dose
    return float(scal.mean()), False
