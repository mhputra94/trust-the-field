"""
Step 5 -- trust gate: turn step-4 diagnostics into accept / acquire_more / invalid,
and catch the dangerous "precise but biased" failure (beam damage) that the
baseline width-only gate misses.

Key idea beyond the starter `estimate()`:
  The baseline accepts when the interval half-width <= tolerance. Beam damage
  gives a NARROW interval (looks precise) yet a BIASED mean -> a wrong accept.
  We add a truth-free *stationarity* check: if the running mean moves by more
  than `stab_tol` between scheduled looks, the specimen is changing, so more
  frames will not converge to truth -> flag invalid(nonstationary).

No training. Uses only observed per-pair measurements and visibilities.
"""

import numpy as np
from scipy.stats import t


def _interval(values, alpha=0.05, planned_looks=3):
    n = len(values)
    hw = float(t.ppf(1 - alpha / (2 * planned_looks), n - 1) * np.std(values, ddof=1) / np.sqrt(n))
    return float(np.mean(values)), hw


def trust_gate(per_pair_scalar, per_pair_vis, looks=(4, 8, 16),
               tolerance=0.03, min_visibility=0.08, stab_tol=0.03, vis_drop_tol=0.08):
    """Sequential decision over scheduled looks.

    per_pair_scalar : scalar measurement from each object/reference pair
    per_pair_vis    : visibility diagnostic from each pair
    Returns dict: decision, reason, value, half_width, visibility, frames,
                  drift_of_mean (look-to-look movement), look (where it stopped).
    """
    scal = np.asarray(per_pair_scalar, float)
    vis = np.asarray(per_pair_vis, float)
    looks = [L for L in looks if L <= len(scal)]

    mean_hist = []
    for i, n in enumerate(looks):
        mean_n, hw_n = _interval(scal[:n])
        vis_n = float(np.median(vis[:n]))
        mean_hist.append(mean_n)
        drift_mean = abs(mean_n - mean_hist[i - 1]) if i > 0 else 0.0
        frames = 2 * n  # object + reference

        # visibility trend: late frames vs early frames. A monotonic contrast
        # loss is the dose/beam-damage signature -> specimen is changing, so a
        # narrow interval is misleadingly precise. Truth-free.
        vis_trend = 1.0
        if n >= 8:
            early = np.median(vis[: n // 2]); late = np.median(vis[n // 2 : n])
            vis_trend = float(late / (early + 1e-9))

        # weak signal -> invalid
        if vis_n < min_visibility:
            return dict(decision="invalid", reason="weak_sideband", value=mean_n,
                        half_width=hw_n, visibility=vis_n, frames=frames,
                        drift_of_mean=drift_mean, vis_trend=vis_trend, look=n)
        # beam damage / nonstationary: contrast decays, or running mean keeps moving
        if (n >= 8 and vis_trend < 1 - vis_drop_tol) or (i > 0 and drift_mean > stab_tol):
            reason = "nonstationary_damage" if vis_trend < 1 - vis_drop_tol else "nonstationary"
            return dict(decision="invalid", reason=reason, value=mean_n,
                        half_width=hw_n, visibility=vis_n, frames=frames,
                        drift_of_mean=drift_mean, vis_trend=vis_trend, look=n)
        # precise enough -> accept
        if hw_n <= tolerance:
            return dict(decision="accept", reason="width_ok", value=mean_n,
                        half_width=hw_n, visibility=vis_n, frames=frames,
                        drift_of_mean=drift_mean, vis_trend=vis_trend, look=n)
        # else keep looking (unless this was the last scheduled look)

    # budget exhausted without meeting precision
    mean_n, hw_n = _interval(scal[:looks[-1]])
    return dict(decision="invalid", reason="precision_budget_exhausted", value=mean_n,
                half_width=hw_n, visibility=float(np.median(vis[:looks[-1]])),
                frames=2 * looks[-1], drift_of_mean=mean_hist[-1] - mean_hist[-2]
                if len(mean_hist) > 1 else 0.0, look=looks[-1])
