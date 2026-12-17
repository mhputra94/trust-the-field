import numpy as np
import pytest
from holo_challenge.core import (
    reconstruct,
    measurement,
    metrics,
    estimate,
    Replay,
    sideband_wave,
)
from holo_challenge.synthetic import simulate


def test_noiseless_phase_sign_reference_correction_and_gauge():
    y, x = np.indices((128, 128)) / 128
    truth = 0.3 * np.sin(2 * np.pi * x)
    background = 0.2 * np.cos(2 * np.pi * y)
    carrier = 2 * np.pi * 28 * x
    obj = 30 * (1 + 0.4 * np.cos(carrier + background + truth))
    ref = 30 * (1 + 0.4 * np.cos(carrier + background))
    result = reconstruct(obj, ref)
    assert metrics(result.phase, truth)["phase_rmse_rad"] < 0.001
    assert measurement(result.phase) * measurement(truth) > 0
    assert metrics(result.phase + 2, truth)["phase_rmse_rad"] < 0.001


def test_reference_noise_is_included_in_repeat_uncertainty():
    objects, references, _ = simulate(6, counts=3, pairs=16)
    phases = [reconstruct(o, r).phase for o, r in zip(objects, references)]
    e = estimate(phases, [0.3] * 16)
    assert e["half_width_rad"] > 0
    assert e["total_frames"] == 32
    more_looks = estimate(phases, [0.3] * 16, planned_looks=8)
    assert more_looks["half_width_rad"] > e["half_width_rad"]


def test_flat_holograms_never_accepted_even_with_zero_variance():
    result = reconstruct(np.ones((128, 128)), np.ones((128, 128)))
    assert (
        estimate([result.phase] * 4, [result.visibility] * 4)["decision"] == "invalid"
    )


def test_replay_no_truth_and_no_reuse():
    a, b, truth = simulate(1, pairs=2)
    replay = Replay(a, b)
    assert not hasattr(replay, "truth")
    obj, _ = replay.next_pair()
    obj[:] = 0
    assert a[0].mean() > 0
    replay.next_pair()
    with pytest.raises(StopIteration):
        replay.next_pair()


def test_bad_shapes_and_overlapping_apertures_fail():
    with pytest.raises(ValueError):
        reconstruct(np.ones((32, 32)), np.ones((64, 64)))
    with pytest.raises(ValueError):
        sideband_wave(np.ones((128, 128)), carrier=(0, 8), radius=8)
    with pytest.raises(ValueError):
        reconstruct(np.full((128, 128), np.nan), np.ones((128, 128)))


def test_gradient_metric_does_not_erase_tilt():
    y, x = np.indices((128, 128))
    assert metrics(0.01 * x, np.zeros((128, 128)))[
        "gradient_rmse_rad_per_pixel"
    ] == pytest.approx(0.01)
