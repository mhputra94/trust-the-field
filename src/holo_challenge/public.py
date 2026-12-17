"""Reconstruct a public vacuum-hologram pair for diagnostic inspection."""

import json
from pathlib import Path
import numpy as np
from PIL import Image
from .core import reconstruct


def dominant_carrier(reference, exclusion=20):
    """Select the strongest non-DC FFT bin in the right half plane.

    This is a diagnostic suggestion, not a guaranteed carrier detector.
    Inspect the marked spectrum before interpreting any phase map.
    """
    h, w = reference.shape
    spectrum = abs(np.fft.fftshift(np.fft.fft2(reference - reference.mean())))
    yy, xx = np.indices(reference.shape)
    allowed = ((yy - h // 2) ** 2 + (xx - w // 2) ** 2 > exclusion**2) & (xx > w // 2)
    search = np.where(allowed, spectrum, 0)
    y, x = np.unravel_index(np.argmax(search), search.shape)
    return (int(y - h // 2), int(x - w // 2)), spectrum


def inspect_pair(root="data/public", output="results/public"):
    root, output = Path(root), Path(output)
    manifest = json.loads((root / "manifest.json").read_text())
    selected = next(
        p
        for p in manifest["pairs"]
        if p["group"] == "Counting-dose10" and p["exposure_label"] == 1.0
    )
    arrays = []
    for role in ("object", "reference"):
        path = root / selected[role]
        with Image.open(path) as im:
            arrays.append(np.asarray(im, dtype=float))
    obj, ref = arrays
    carrier, spectrum = dominant_carrier(ref)
    radius = 12
    result = reconstruct(obj, ref, carrier=carrier, radius=radius)
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "vacuum_phase_rad.npy", result.phase)
    report = {
        "pair": selected,
        "carrier_bins": list(carrier),
        "aperture_radius_bins": radius,
        "visibility": result.visibility,
        "phase_std_rad": float(result.phase.std()),
        "note": "Exploratory single vacuum pair. No independent repeats, calibrated interval, or magnetic/electric field inference.",
    }
    (output / "vacuum_pair.json").write_text(json.dumps(report, indent=2) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    axes[0].imshow(obj, cmap="gray")
    axes[0].set_title("Experimental object-labelled hologram")
    axes[1].imshow(np.log1p(spectrum), cmap="magma")
    axes[1].add_patch(
        plt.Circle(
            (ref.shape[1] // 2 + carrier[1], ref.shape[0] // 2 + carrier[0]),
            radius,
            fill=False,
            color="cyan",
        )
    )
    axes[1].set_title("Reference FFT and selected aperture")
    image = axes[2].imshow(result.phase, cmap="viridis")
    axes[2].set_title("Reference-corrected phase / rad")
    fig.colorbar(image, ax=axes[2], shrink=0.7)
    for ax in axes:
        ax.axis("off")
    fig.savefig(output / "vacuum_pair.png", dpi=150)
    plt.close(fig)
    return report
