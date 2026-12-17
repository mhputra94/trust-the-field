"""Acquisition replay + confidence overlay (challenge brief deliverables).

Top row  : sequential decision replay -- running estimate +/- interval at looks
           4/8/16 vs the known truth, with the accept/acquire/invalid verdict.
Bottom   : confidence overlay -- reconstructed phase with its per-pixel
           uncertainty (std across frames / sqrt n) drawn on top.

Run from repo root:  python scripts/replay_demo.py
"""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import t as student_t
from holo_challenge import noise_sim as ns
from holo_challenge.core import reconstruct, measurement
from holo_challenge.trust_gate import trust_gate

TOL = 0.03; LOOKS = (4, 8, 16)


def hw(v):
    n = len(v); return float(student_t.ppf(1 - 0.05 / (2 * 3), n - 1) * np.std(v, ddof=1) / np.sqrt(n))


def run_scene(seed, cfg):
    o, r, _, _ = ns.simulate(seed, cfg)
    scal, vis, ph = [], [], []
    for i in range(cfg.pairs):
        rec = reconstruct(o[i], r[i]); scal.append(measurement(rec.phase)); vis.append(rec.visibility); ph.append(rec.phase)
    scal = np.array(scal); vis = np.array(vis); ph = np.stack(ph)
    truth = ns.base_scene(seed)[0]; ts = measurement(truth)
    d = trust_gate(scal, vis, LOOKS, TOL)
    return scal, vis, ph, truth, ts, d


def main():
    base = ns.NoiseConfig()
    def only(**kw):
        c = ns.clean_config(base)
        for k, v in kw.items(): setattr(c, k, v)
        return c
    scenes = [("clean", 101, ns.clean_config(base)),
              ("fringe vibration", 101, only(fringe_phase_std=0.30, fringe_freq_std=0.05)),
              ("beam damage", 101, only(damage_phase_frac=0.15, damage_vis_frac=0.20))]
    col = {"accept": "C2", "invalid": "C3", "acquire_more": "C1"}

    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for j, (title, seed, cfg) in enumerate(scenes):
        scal, vis, ph, truth, ts, d = run_scene(seed, cfg)
        # --- replay: estimate +/- interval at each look ---
        xs, ms, es = [], [], []
        for n in LOOKS:
            xs.append(n); ms.append(scal[:n].mean()); es.append(hw(scal[:n]))
        a = ax[0, j]
        a.errorbar(xs, ms, yerr=es, fmt="o-", capsize=5, color="C0", label="estimate ± interval")
        a.axhline(ts, color="k", ls="--", lw=1.3, label="truth")
        a.axhspan(ts - TOL, ts + TOL, color="k", alpha=0.07, label="±tolerance")
        a.axvline(d["look"], color=col.get(d["decision"], "gray"), ls=":", lw=1.5)
        a.set_title(f"{title}\nverdict: {d['decision'].upper()} ({d.get('reason','')}) @ look {d['look']}",
                    fontsize=10, color=col.get(d["decision"], "k"))
        a.set_xlabel("look (frames averaged)"); a.set_xticks(LOOKS)
        if j == 0: a.set_ylabel("phase measurement (rad)"); a.legend(fontsize=8)

        # --- confidence overlay: phase + per-pixel uncertainty ---
        n = d["look"]; pmap = ph[:n].mean(0); pmap -= pmap.mean()
        unc = ph[:n].std(0) / np.sqrt(n)
        b = ax[1, j]
        b.imshow(pmap, origin="lower", cmap="viridis")
        # overlay high-uncertainty regions as red veil + contour
        hi = unc / (np.percentile(unc, 99) + 1e-9)
        b.imshow(np.dstack([np.ones_like(hi), np.zeros_like(hi), np.zeros_like(hi), np.clip(hi, 0, 1) * 0.6]),
                 origin="lower")
        b.contour(unc, levels=3, colors="white", linewidths=0.5, alpha=0.6)
        b.set_title(f"phase + uncertainty overlay (mean unc={unc.mean():.3f} rad)", fontsize=9)
        b.set_xticks([]); b.set_yticks([])
    fig.suptitle("Acquisition replay (top) + confidence overlay (bottom)", fontsize=13)
    fig.tight_layout(); import os; os.makedirs("results", exist_ok=True)
    fig.savefig("results/replay_overlay.png", dpi=130, bbox_inches="tight")
    print("saved results/replay_overlay.png")
    for title, seed, cfg in scenes:
        *_, d = run_scene(seed, cfg)
        print(f"  {title:18s} -> {d['decision']:12s} ({d.get('reason','')})")


if __name__ == "__main__":
    main()
