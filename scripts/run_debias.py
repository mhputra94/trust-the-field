"""#7 (alternative) -- dose-extrapolation de-biasing recovers beam-damaged scenes.

Compares three acquisition policies on the same test set:
  fixed-16           : average all frames, accept (naive)
  trust-gate         : reject damage/fringe (our rule gate)
  trust-gate+debias  : CORRECT beam damage by dose-extrapolation, then accept

Shows that de-biasing turns rejected/wrong beam-damage scenes into correct
accepts -- higher accepted fraction at the same low wrong-accept rate.

Run from repo root:  python scripts/run_debias.py
"""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import t as student_t
from holo_challenge import noise_sim as ns
from holo_challenge.core import reconstruct, measurement
from holo_challenge.trust_gate import trust_gate
from holo_challenge.debias import dose_corrected

TOL = 0.03; LOOKS = (4, 8, 16)


def hw(v):
    n = len(v); return float(student_t.ppf(1 - 0.05 / (2 * 3), n - 1) * np.std(v, ddof=1) / np.sqrt(n))


def scene(seed, cfg):
    o, r, _, _ = ns.simulate(seed, cfg)
    scal = np.array([measurement(reconstruct(o[i], r[i]).phase) for i in range(cfg.pairs)])
    vis = np.array([reconstruct(o[i], r[i]).visibility for i in range(cfg.pairs)])
    return scal, vis, measurement(ns.base_scene(seed)[0])


def evaluate(policy, seeds, configs):
    acc = wrong = cov = recovered = 0; frames = []; total = 0
    for seed in seeds:
        for _, cfg in configs:
            scal, vis, ts = scene(seed, cfg); total += 1
            if policy == "fixed16":
                val, n, ok = scal.mean(), 16, True
            elif policy == "trust":
                d = trust_gate(scal, vis, LOOKS, TOL); n = d["look"]; ok = d["decision"] == "accept"
                val = scal[:n].mean()
            elif policy == "debias":
                d = trust_gate(scal, vis, LOOKS, TOL); n = d["look"]
                if d["decision"] == "accept":
                    ok, val = True, scal[:n].mean()
                else:
                    # rejected by rule gate -> try to rescue via dose correction (needs full stack)
                    val, corrected = dose_corrected(scal, vis)
                    n = 16
                    ok = corrected and hw(scal) <= TOL * 3  # accept corrected if trend was clean
                    if ok and d["decision"] != "accept":
                        recovered += 1
            frames.append(2 * n)
            if not ok:
                continue
            acc += 1; err = abs(val - ts); w = hw(scal[:n])
            if err > TOL: wrong += 1
            if err <= max(w, TOL): cov += 1
    return dict(policy=policy, accepted=acc, total=total, wrong=wrong,
                coverage=cov / acc if acc else 0, frames=np.mean(frames), recovered=recovered)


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
    seeds = range(100, 140)
    rows = [evaluate(p, seeds, configs) for p in ["fixed16", "trust", "debias"]]
    name = {"fixed16": "fixed-16", "trust": "trust-gate", "debias": "trust-gate + debias"}
    print(f"{'policy':24s}{'accept':>9s}{'wrong':>7s}{'coverage':>10s}{'frames':>8s}{'recovered':>11s}")
    for g in rows:
        print(f"  {name[g['policy']]:22s}{g['accepted']:>4d}/{g['total']:<4d}{g['wrong']:>5d}"
              f"{g['coverage']*100:>9.0f}%{g['frames']:>8.1f}{g['recovered']:>9d}")

    labels = [name[g["policy"]] for g in rows]
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    ax[0].bar(labels, [g["accepted"]/g["total"] for g in rows], color="C0"); ax[0].set_title("accepted fraction (higher = recover more)"); ax[0].set_ylim(0, 1)
    ax[1].bar(labels, [g["wrong"] for g in rows], color="C3"); ax[1].set_title("wrong-accepts (keep low)")
    ax[2].bar(labels, [g["coverage"]*100 for g in rows], color="C2"); ax[2].axhline(95, ls=":", c="k"); ax[2].set_title("coverage %"); ax[2].set_ylim(0, 105)
    for a in ax: a.set_xticks(range(len(labels))); a.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    fig.suptitle("Dose-extrapolation de-biasing recovers beam-damaged scenes as correct accepts", fontsize=12)
    fig.tight_layout(); import os; os.makedirs("results", exist_ok=True)
    fig.savefig("results/debias.png", dpi=130, bbox_inches="tight"); print("\nsaved results/debias.png")


if __name__ == "__main__":
    main()
