"""Smoke checks for focus bracket comparison and edge-profile overshoot marking."""

import numpy as np

from ringbench.demo import survey_frames
from ringbench.quality import focus_brackets, focus_grid
from ringbench.optical_quality import inspect_edge, _profile_overshoot
from ringbench.values import InputError


def main():
    frames = survey_frames()
    first, second = frames[0], frames[2]
    params = {"cell_px": 32, "minimum_structure": 0.025, "minimum_ratio": 0.09}

    single, single_arrays = focus_grid(first, dict(params))
    assert single["title"] == "Optical focus field"
    assert single_arrays["main"].shape == first.shape
    print("single focus field:", single["statistics"])

    coverage = dict(params, focus_priority="coverage")
    report_a, arrays_a = focus_brackets(first, second, coverage)
    assert report_a["statistics"]["focus_priority"] == "coverage"
    assert report_a["statistics"]["adopted_capture_index"] in (0, 1)
    assert arrays_a["main"].shape == first.shape
    assert {"main", "support", "uncertain", "first_support", "second_support"} <= arrays_a.keys()
    print("coverage mode:", report_a["statistics"])
    assert report_a["windows"] and all("first_relative_sharpness" in row for row in report_a["windows"])

    weakest = dict(params, focus_priority="weakest")
    report_b, arrays_b = focus_brackets(first, second, weakest)
    assert report_b["statistics"]["focus_priority"] == "weakest"
    print("weakest mode:", report_b["statistics"])

    # Determinism / reproducibility of the stored report.
    again, _ = focus_brackets(first, second, coverage)
    assert again["statistics"] == report_a["statistics"]

    # Shape mismatch must be refused.
    cropped = second.crop(slice(0, 200), slice(0, 300))
    try:
        focus_brackets(first, cropped, coverage)
    except InputError as exc:
        print("shape guard:", exc)
    else:
        raise AssertionError("mismatched shapes were accepted")

    # Edge resolution on a synthetic slanted dark/bright target built into a frame.
    h, w = 220, 260
    y, x = np.indices((h, w))
    edge_y = 110 + 0.15 * (x - w / 2)
    linear = np.where(y < edge_y, 0.72, 0.18)
    # Add a bright ringing overshoot just beyond the edge on the bright plateau side.
    from ringbench.optical_quality import _edge_geometry

    markers = np.array([[128.0, 40.0], [134.0, 180.0]])
    geometry = _edge_geometry(markers, (h, w))
    ring = (geometry.signed_distance < -7.5) & (geometry.signed_distance >= -10.0)
    linear = np.where(ring, 0.9, linear)
    linear = np.clip(linear + 0.004 * np.sin(y * 0.9), 0, 1)
    from ringbench.colour import linear_to_srgb
    from ringbench.frame import Frame, Scene

    rgb = linear_to_srgb(np.repeat(linear[..., None], 3, axis=2))
    scene = Scene.read({"name": "edge target", "mm_per_pixel": 0.01})
    target = Frame(rgb, np.ones((h, w), dtype=bool), scene)
    edge_params = {"markers": markers.tolist(), "half_width_px": 12.0, "overshoot_limit": 0.02}
    edge_report, edge_arrays = inspect_edge(target, edge_params)
    stats = edge_report["statistics"]
    print("edge stats:", {k: v for k, v in stats.items() if "mtf" in k or "overshoot" in k or "excursion" in k})
    print("overshoot block:", edge_report["overshoot"])
    assert edge_report["overshoot"]["overshoot"] is True
    assert stats["overshoot"] is True
    assert stats["bright_excursion"] > 0.02
    assert stats["dark_excursion"] == 0.0
    assert stats["mtf50_cycles_per_px"] is not None

    # Same profile with a generous limit must not flag, while MTF stays available.
    relaxed = dict(edge_params, overshoot_limit=0.5)
    calm_report, _ = inspect_edge(target, relaxed)
    assert calm_report["overshoot"]["overshoot"] is False
    assert calm_report["statistics"]["mtf50_cycles_per_px"] == stats["mtf50_cycles_per_px"]
    print("relaxed limit overshoot:", calm_report["overshoot"]["overshoot"])

    # Unit-level boundary check of the helper (plateaux order must not matter).
    series = np.array([0.1, 0.12, 0.5, 0.9, 0.8])
    flagged = _profile_overshoot(series, 0.75, 0.15, 0.05)
    assert flagged["overshoot"] is True and flagged["bright_excursion"] == 0.15
    assert flagged["dark_excursion"] == 0.05
    assert flagged["bright_plateau"] == 0.75 and flagged["dark_plateau"] == 0.15
    print("helper:", flagged)
    print("ALL SMOKE CHECKS PASSED")


if __name__ == "__main__":
    main()
