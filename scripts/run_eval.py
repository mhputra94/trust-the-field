"""Step 5 evaluation, aligned to the challenge brief.

Reports, per policy, the metrics the brief asks for:
  - accepted-scene fraction
  - confidently-wrong decisions (accepted but |error| > tolerance)
  - INTERVAL COVERAGE  (truth inside the reported interval, on accepted scenes)
  - interval width (half-width)
  - PHASE and PHASE-GRADIENT RMSE on accepted scenes
  - frame cost (object + reference acquisitions)

Policies compared:
  fixed-4, fixed-16   -> fixed-frame averaging baselines (same spatial resolution)
  baseline-gate       -> starter width-only sequential gate
  trust-gate          -> ours (adds visibility-trend + stationarity checks)

Run from repo root:  python scripts/run_eval.py
"""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import t as student_t
from holo_challenge import noise_sim as ns
from holo_challenge.core import reconstruct, measurement
from holo_challenge.trust_gate import trust_gate

TOL = 0.03
LOOKS = (4, 8, 16)
BORDER = 8   # ignore frame edge for map metrics


def half_width(v, planned_looks=3, alpha=0.05):
    n = len(v)
    return float(student_t.ppf(1 - alpha / (2 * planned_looks), n - 1) * np.std(v, ddof=1) / np.sqrt(n))


def grad_rms(a, b):
    ay, ax = np.gradient(a); by, bx = np.gradient(b)
    d = np.hypot(ay - by, ax - bx)[BORDER:-BORDER, BORDER:-BORDER]
    return float(np.sqrt(np.mean(d ** 2)))


def phase_rms(a, b):
    d = (a - b)[BORDER:-BORDER, BORDER:-BORDER]
    return float(np.sqrt(np.mean(d ** 2)))


def scene(seed, cfg):
    """Reconstruct all pairs; return per-pair scalar+vis+phase and truth."""
    o, r, _, _ = ns.simulate(seed, cfg)
    scal, vis, phases = [], [], []
    for i in range(cfg.pairs):
        rec = reconstruct(o[i], r[i])
        scal.append(measurement(rec.phase)); vis.append(rec.visibility); phases.append(rec.phase)
    truth = ns.base_scene(seed)[0]
    return np.array(scal), np.array(vis), np.stack(phases), truth, measurement(truth)


def decide(policy, scal, vis):
    """Return (look_n, accepted_bool)."""
    if policy == "fixed4":  return 4, True
    if policy == "fixed16": return 16, True
    # sequential gates
    if policy == "baseline":
        for n in LOOKS:
            if np.median(vis[:n]) < 0.08:  return n, False
            if half_width(scal[:n]) <= TOL: return n, True
        return 16, False
    if policy == "trust":
        d = trust_gate(scal, vis, LOOKS, TOL)
        return d["look"], d["decision"] == "accept"


def evaluate(policy, seeds, configs):
    accepted = wrong = covered = 0
    widths, frames, phrms, grrms = [], [], [], []
    total = 0
    for seed in seeds:
        for _, cfg in configs:
            scal, vis, phases, truth_map, truth_s = scene(seed, cfg); total += 1
            n, acc = decide(policy, scal, vis)
            frames.append(2 * n)
            if not acc:
                continue
            accepted += 1
            mean_s = float(scal[:n].mean()); hw = half_width(scal[:n])
            err = abs(mean_s - truth_s)
            widths.append(hw)
            if err > TOL: wrong += 1
            if err <= hw: covered += 1
            pmap = phases[:n].mean(0); pmap -= pmap.mean()
            phrms.append(phase_rms(pmap, truth_map))
            grrms.append(grad_rms(pmap, truth_map))
    return dict(policy=policy, accepted=accepted, total=total, wrong=wrong,
                coverage=(covered / accepted) if accepted else 0.0,
                width=float(np.mean(widths)) if widths else 0.0,
                phase_rmse=float(np.mean(phrms)) if phrms else 0.0,
                grad_rmse=float(np.mean(grrms)) if grrms else 0.0,
                frames=float(np.mean(frames)))


def main():
    base = ns.NoiseConfig()
    def only(**kw):
        c = ns.clean_config(base)
        for k, v in kw.items(): setattr(c, k, v)
        return c
    configs = [("clean", ns.clean_config(base)), ("drift", only(drift_px=0.8)),
               ("fringe", only(fringe_phase_std=0.30, fringe_freq_std=0.05)),
               ("damage", only(damage_phase_frac=0.15, damage_vis_frac=0.20)),
               ("stigmator", only(stigmator_strength=0.02)), ("all", base)]
    seeds = range(100, 140)   # 40 scenes x 6 = 240 cases
    policies = ["fixed4", "fixed16", "baseline", "trust"]
    rows = [evaluate(p, seeds, configs) for p in policies]

    name = {"fixed4": "fixed-4", "fixed16": "fixed-16", "baseline": "baseline-gate", "trust": "trust-gate (ours)"}
    print(f"{'policy':20s}{'accept':>9s}{'wrong':>7s}{'coverage':>10s}{'width':>9s}"
          f"{'phaseRMSE':>11s}{'gradRMSE':>10s}{'frames':>8s}")
    for g in rows:
        print(f"  {name[g['policy']]:18s}{g['accepted']:>4d}/{g['total']:<4d}{g['wrong']:>5d}"
              f"{g['coverage']*100:>9.0f}%{g['width']:>9.4f}{g['phase_rmse']:>11.4f}"
              f"{g['grad_rmse']:>10.4f}{g['frames']:>8.1f}")

    # figure: 4 key metrics
    labels = [name[g["policy"]] for g in rows]
    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    ax[0].bar(labels, [g["accepted"]/g["total"] for g in rows], color="C0"); ax[0].set_title("accepted fraction"); ax[0].set_ylim(0, 1)
    ax[1].bar(labels, [g["wrong"] for g in rows], color="C3"); ax[1].set_title("confidently-wrong (lower better)")
    ax[2].bar(labels, [g["coverage"]*100 for g in rows], color="C2"); ax[2].axhline(95, ls=":", c="k", label="95% target"); ax[2].set_title("interval coverage %"); ax[2].legend(fontsize=8); ax[2].set_ylim(0, 105)
    ax[3].bar(labels, [g["frames"] for g in rows], color="C4"); ax[3].set_title("frame cost (obj+ref)")
    for a in ax: a.set_xticks(range(len(labels))); a.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
    fig.suptitle("Trust-the-field metrics (40 scenes x 6 noise): coverage, wrong-accepts, frame cost", fontsize=12)
    fig.tight_layout(); import os; os.makedirs("results", exist_ok=True)
    fig.savefig("results/eval_metrics.png", dpi=130, bbox_inches="tight")
    print("\nsaved results/eval_metrics.png")


if __name__ == "__main__":
    main()
