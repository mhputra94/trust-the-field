"""Run a small reproducible replay, with separate evaluator-only truth access."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .core import Replay, reconstruct, estimate, measurement, metrics
from .synthetic import simulate

LOOKS = (4, 8, 16)


def run(output, *, split="validation"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Scene seed, count level and visibility are assigned before evaluating.
    # Validation/test use different scene seeds; do not tune on test outcomes.
    start = {"validation": 100, "test": 10000}[split]
    rows, histories = [], []
    examples = None
    for index, (counts, visibility) in enumerate(
        [(2, 0.35), (5, 0.35), (15, 0.35), (50, 0.35), (15, 0.0), (50, 0.04)]
    ):
        objects, references, truth = simulate(
            start + index, counts=counts, visibility=visibility
        )
        replay = Replay(objects, references)
        phases, visibilities, estimates, maps = [], [], {}, {}
        # Precomputed controls read the complete replay separately from policy
        # selection. No truth enters estimate() or the selected stopping index.
        for n in range(1, LOOKS[-1] + 1):
            obj, ref = replay.next_pair()
            result = reconstruct(obj, ref)
            phases.append(result.phase)
            visibilities.append(result.visibility)
            if n in LOOKS:
                e = estimate(phases, visibilities, planned_looks=len(LOOKS))
                estimates[n], maps[n] = e, np.mean(phases, axis=0)
                histories.append({"scene": index, "look": n, **e})
        stop = next(
            (n for n in LOOKS if estimates[n]["decision"] != "acquire_more"), LOOKS[-1]
        )
        for policy, n in (("always_4", 4), ("always_16", 16), ("quality_gate", stop)):
            e = estimates[n].copy()
            if policy != "quality_gate":
                e["decision"] = "accept"  # controls expose all their failures
            elif e["decision"] == "acquire_more":
                e["decision"] = "invalid"
                e["reason"] = "precision_budget_exhausted"
            else:
                e["reason"] = (
                    "weak_sideband" if e["decision"] == "invalid" else "width_threshold"
                )
            truth_value = measurement(truth)  # evaluator starts here
            row = {
                "scene": index,
                "split": split,
                "policy": policy,
                **e,
                **metrics(maps[n], truth),
                "truth_rad": truth_value,
                "interval_covers_truth": bool(
                    e["lower_rad"] <= truth_value <= e["upper_rad"]
                ),
                "wrong_accept": bool(
                    e["decision"] == "accept"
                    and abs(e["estimate_rad"] - truth_value) > 0.03
                ),
            }
            rows.append(row)
        if index == 1:
            examples = (
                objects[0],
                truth,
                maps[stop],
                np.std(phases[:stop], axis=0, ddof=1) / np.sqrt(stop),
            )
    fields = sorted(set().union(*(r.keys() for r in rows)))
    with (output / "measurements.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "split": split,
        "tolerance_rad": 0.03,
        "scheduled_pairs": list(LOOKS),
        "note": "Six procedural scenes with known phase. Interval coverage includes reconstruction bias.",
        "policies": {},
    }
    for policy in ("always_4", "always_16", "quality_gate"):
        selected = [r for r in rows if r["policy"] == policy]
        accepted = [r for r in selected if r["decision"] == "accept"]
        summary["policies"][policy] = {
            "accepted_coverage": len(accepted) / len(selected),
            "mean_total_frames": float(np.mean([r["total_frames"] for r in selected])),
            "accepted_measurement_mae_rad": float(
                np.mean([r["measurement_error_rad"] for r in accepted])
            )
            if accepted
            else None,
            "interval_coverage_all": float(
                np.mean([r["interval_covers_truth"] for r in selected])
            ),
            "wrong_accept_fraction_all": sum(r["wrong_accept"] for r in selected)
            / len(selected),
            "wrong_accept_fraction_accepted": sum(r["wrong_accept"] for r in accepted)
            / len(accepted)
            if accepted
            else None,
        }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "replay_history.json").write_text(json.dumps(histories, indent=2) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(13, 3), layout="constrained")
    for ax, array, title in zip(
        axes,
        examples,
        [
            "One object hologram",
            "Known phase / rad",
            "Reconstruction / rad",
            "Repeat SEM / rad",
        ],
    ):
        artist = ax.imshow(array, cmap="gray" if "hologram" in title else "viridis")
        ax.set_title(title)
        ax.axis("off")
        fig.colorbar(artist, ax=ax, shrink=0.65)
    fig.savefig(output / "baseline.png", dpi=150)
    plt.close(fig)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/demo")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()
    print(json.dumps(run(args.output, split=args.split), indent=2))


if __name__ == "__main__":
    main()
