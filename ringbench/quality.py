"""Image quality screening for optical section photo images and on-site camera checks."""

from itertools import product

import numpy as np
from scipy import ndimage

from .colour import robust_location, luminance_from_frame
from .cover import area_mm2, summaries
from .spatial import read_polygon
from .values import InputError, integer, rounded, value_range


def item_statistics(values, min_count):
    if len(values) < min_count:
        return {"valid": False, "median": None, "noise": None, "measured_range": None}
    centre, noise = robust_location(values)
    low, high = np.percentile(values, (5, 95))
    return {"valid": True, "median": rounded(centre), "noise": rounded(noise), "measured_range": rounded(high - low)}


def uniform_blocks(shape, width):
    row_edges = list(range(0, shape[0], width)) + [shape[0]]
    column_edges = list(range(0, shape[1], width)) + [shape[1]]
    for (top, bottom), (left, right) in product(zip(row_edges[:-1], row_edges[1:]), zip(column_edges[:-1], column_edges[1:])):
        yield slice(top, bottom), slice(left, right)


def flatness_grid(frame, params):
    vertices, selected = read_polygon(params.get("points"), frame.shape)
    luminance, valid = luminance_from_frame(frame)
    samples = luminance[selected & valid]
    if len(samples) < 10:
        raise InputError("Choose a check target with at least ten measured pixels.")
    width = integer(params.get("cell_px", 24), "Grid cell size (pixels)", 8, 100)
    limit_c = value_range(params.get("maximum_deviation", .09), "Allowed difference from field median", .002, 1)
    min_support = value_range(params.get("coverage", 0.75), "Grid cell minimum coverage", 0.05, 1)
    median, dispersion = robust_location(samples)
    report = []
    highlights = np.zeros(frame.shape, dtype=bool)
    checked = np.zeros(frame.shape, dtype=bool)
    deviations = np.full(frame.shape, np.nan, dtype=float)
    for row, col in uniform_blocks(frame.shape, width):
        measured = selected[row, col] & valid[row, col]
        count = int(selected[row, col].sum())
        if count == 0:
            continue
        values = luminance[row, col][measured]
        coverage = len(values) / count
        qualified = coverage >= min_support and len(values) >= 4
        stat = item_statistics(values, 4)
        difference = stat["median"] - median if qualified else np.nan
        fails = qualified and abs(difference) > limit_c
        if qualified:
            checked[row, col] = measured
            deviations[row, col][measured] = luminance[row, col][measured] - median
        if fails:
            highlights[row, col] = measured
        report.append(
            {
                "box": [col.start, row.start, col.stop, row.stop], "measured": len(values), "requested": count,
                "coverage": round(coverage, 4), "median": stat["median"], "difference": rounded(difference),
                "scatter": stat["noise"], "decision": "uneven" if fails else "comparable" if qualified else "need retake",
            }
        )
    top = sorted(report, key=lambda item: (item["difference"] is not None, abs(item["difference"] or 0)), reverse=True)
    return {
        "title": "Flat target consistency",
        "annotation": vertices.tolist(),
        "statistics": {
            "field_median": rounded(median), "field_mad": rounded(dispersion),
            "checked_pixels": int(checked.sum()), "uneven_pixels": int(highlights.sum()),
            "unusable_cells": sum(item["decision"] == "need retake" for item in report),
        },
        "cells": top[:120],
        "legend": "A flat target test assumes the target is physically uniform during the survey.",
    }, {"main": deviations, "support": checked, "uncertain": highlights}


def _normalised_variance(data, support, window):
    weighted = np.where(support, data, 0)
    mean = ndimage.uniform_filter(weighted, size=window, mode="constant")
    square = ndimage.uniform_filter(weighted ** 2, size=window, mode="constant")
    keep = ndimage.uniform_filter(support.astype(float), size=window, mode="constant")
    average = np.divide(mean, keep, out=np.zeros_like(mean), where=keep > 0.01)
    energy = np.divide(square, keep, out=np.zeros_like(square), where=keep > 0.01)
    variance = np.maximum(0, energy - average ** 2)
    return np.sqrt(variance), keep


def _laplacian_magnitude(lights, support):
    stencil = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
    fully_sampled = ndimage.convolve(support.astype(int), stencil, mode="constant") == 5
    laplace_stencil = stencil.copy()
    laplace_stencil[1, 1] = -4
    laplace = ndimage.convolve(np.where(support, lights, 0), laplace_stencil, mode="nearest")
    return np.abs(laplace), fully_sampled


def _focus_planes(frame, detail_min, window):
    light, valid = luminance_from_frame(frame)
    local_spread, filled = _normalised_variance(light, valid, 5)
    curvature, fully_sampled = _laplacian_magnitude(light, valid)
    measured = valid & (filled > 0.92) & fully_sampled
    informative = measured & (local_spread >= detail_min)
    output = np.full(frame.shape, np.nan)
    np.divide(curvature, local_spread, out=output, where=informative)
    return light, measured, informative, output


def _focus_tiles(frame, selected, detail_min, width, limit):
    _, measured, informative, output = _focus_planes(frame, detail_min, 5)
    low = np.zeros(frame.shape, dtype=bool)
    rows = []
    for ys, xs in uniform_blocks(frame.shape, width):
        in_tile = informative[ys, xs]
        seen = int(in_tile.sum())
        if not np.any(selected[ys, xs]):
            continue
        sample = output[ys, xs][in_tile]
        score = float(np.percentile(sample, 60)) if seen >= 6 else np.nan
        flagged = bool(np.isfinite(score) and score < limit)
        if flagged:
            low[ys, xs] = in_tile
        rows.append(
            {"window": [xs.start, ys.start, xs.stop, ys.stop], "pixels_with_detail": seen,
             "supported_pixels": int((measured & selected)[ys, xs].sum()),
             "score": score, "relative_sharpness": rounded(score),
             "likely_soft": flagged, "has_measurable_detail": seen >= 6}
        )
    return rows, output, measured, informative, low


def focus_grid(frame, params):
    vertices, selected = read_polygon(params.get("points"), frame.shape)
    detail_min = value_range(params.get("minimum_structure", .025), "Minimum detail contrast", .002, 1)
    width = integer(params.get("cell_px", 32), "Focus tile size", 12, 120)
    limit = value_range(params.get("minimum_ratio", 0.09), "Minimum relative sharpness", 0.01, 0.8)
    rows, output, measured, informative, low = _focus_tiles(frame, selected, detail_min, width, limit)
    for item in rows:
        item.pop("score", None)
    selected_measured = measured & selected
    selected_informative = informative & selected
    return {
        "title": "Optical focus field",
        "annotation": vertices.tolist(),
        "statistics": {
            "supported_pixels": int(selected_measured.sum()), "informative_pixels": int(selected_informative.sum()),
            "soft_patches": sum(item["likely_soft"] for item in rows),
            "uniform_patches": sum(not item["has_measurable_detail"] for item in rows),
        },
        "windows": rows[:120],
        "legend": "A low-texture scene cannot provide a focus check, even if it looks soft.",
    }, {"main": output, "support": selected_informative, "uncertain": low}


FOCUS_PRIORITIES = {
    "coverage": "Keep as many measured original pixels as possible",
    "weakest": "Make the weakest focus tile as clear as possible",
}


def focus_brackets(first, second, params):
    if first.shape != second.shape or abs(first.metadata.mm_per_pixel / second.metadata.mm_per_pixel - 1) > .005:
        raise InputError("Choose focus brackets of the same wood view on the same grid and scale.")
    vertices, selected = read_polygon(params.get("points"), first.shape)
    detail_min = value_range(params.get("minimum_structure", .025), "Minimum detail contrast", .002, 1)
    width = integer(params.get("cell_px", 32), "Focus tile size", 12, 120)
    limit = value_range(params.get("minimum_ratio", 0.09), "Minimum relative sharpness", 0.01, 0.8)
    priority = params.get("focus_priority", "coverage")
    if priority not in FOCUS_PRIORITIES:
        raise InputError("Choose either measured coverage or weakest-tile clarity as the focus priority.")
    first_rows, first_output, first_measured, first_informative, first_low = _focus_tiles(
        first, selected, detail_min, width, limit
    )
    second_rows, second_output, second_measured, second_informative, second_low = _focus_tiles(
        second, selected, detail_min, width, limit
    )
    if not first_rows:
        raise InputError("Draw a rectangle that covers at least one focus tile.")
    by_window = {tuple(item["window"]): item for item in first_rows}
    paired = []
    for item in second_rows:
        mate = by_window.get(tuple(item["window"]))
        if mate is not None:
            paired.append((mate, item))
    if not paired:
        raise InputError("The two focus brackets do not share a tiled region inside the rectangle.")
    first_coverage = sum(item["supported_pixels"] for item in first_rows)
    second_coverage = sum(item["supported_pixels"] for item in second_rows)
    shared = [
        (a, b) for a, b in paired
        if a["has_measurable_detail"] and b["has_measurable_detail"]
    ]
    if not shared:
        raise InputError("No tile has measurable real texture in both focus brackets.")
    first_weakest = min(a["score"] for a, b in shared)
    second_weakest = min(b["score"] for a, b in shared)
    coverage_choice = 0 if first_coverage >= second_coverage else 1
    weakest_choice = 0 if first_weakest >= second_weakest else 1
    adopted = coverage_choice if priority == "coverage" else weakest_choice
    tiles = []
    for a, b in paired:
        tiles.append({
            "window": a["window"],
            "first_relative_sharpness": a["relative_sharpness"], "second_relative_sharpness": b["relative_sharpness"],
            "first_pixels_with_detail": a["pixels_with_detail"], "second_pixels_with_detail": b["pixels_with_detail"],
            "first_supported_pixels": a["supported_pixels"], "second_supported_pixels": b["supported_pixels"],
            "first_likely_soft": a["likely_soft"], "second_likely_soft": b["likely_soft"],
            "comparable_tile": a["has_measurable_detail"] and b["has_measurable_detail"],
        })
    if adopted == 0:
        main, support, uncertain = first_output, first_informative & selected, first_low
    else:
        main, support, uncertain = second_output, second_informative & selected, second_low
    names = [first.metadata.name, second.metadata.name]
    statistics = {
        "focus_priority": priority,
        "adopted_capture": names[adopted], "adopted_capture_index": adopted,
        "coverage_choice": names[coverage_choice], "weakest_tile_choice": names[weakest_choice],
        "first_measured_pixels": int((first_measured & selected).sum()),
        "second_measured_pixels": int((second_measured & selected).sum()),
        "first_informative_pixels": int((first_informative & selected).sum()),
        "second_informative_pixels": int((second_informative & selected).sum()),
        "first_weakest_tile_sharpness": rounded(first_weakest),
        "second_weakest_tile_sharpness": rounded(second_weakest),
        "tiles_compared": len(tiles), "texture_tiles": len(shared),
        "first_soft_patches": sum(item["first_likely_soft"] for item in tiles),
        "second_soft_patches": sum(item["second_likely_soft"] for item in tiles),
    }
    return {
        "title": "Optical focus field bracket comparison",
        "annotation": vertices.tolist(),
        "statistics": statistics,
        "windows": tiles[:120],
        "legend": (
            "The same rectangle and tile reading is applied to both brackets. Every compared tile needs measured "
            "texture in both photographs; the adopted photograph is chosen by measured coverage or weakest-tile clarity."
        ),
    }, {"main": main, "support": support, "uncertain": uncertain,
        "first_support": first_informative & selected, "second_support": second_informative & selected}


def _edge_pair_support(luminance, valid, axis, step):
    plus = np.roll(luminance, -step, axis=axis)
    minus = np.roll(luminance, step, axis=axis)
    a = np.roll(valid, step, axis=axis)
    b = np.roll(valid, -step, axis=axis)
    if axis == 0:
        a[:step] = False
        b[-step:] = False
    else:
        a[:, :step] = False
        b[:, -step:] = False
    paired = valid & a & b
    return paired, np.where(paired, plus - minus, np.nan)


def symmetry_check(frame, params):
    vertices, selected = read_polygon(params.get("points"), frame.shape)
    light, valid = luminance_from_frame(frame)
    minimum = value_range(params.get("delta_light", .065), "Minimum clear boundary difference", .002, 1)
    spacing = integer(params.get("radius_px", 4), "Opposite reference distance", 1, 16)
    y_valid, y_gradient = _edge_pair_support(light, valid, 0, spacing)
    x_valid, x_gradient = _edge_pair_support(light, valid, 1, spacing)
    ready = y_valid & x_valid & selected
    failure = ready & (np.abs(y_gradient - x_gradient) > minimum)
    strength = np.where(ready, np.abs(y_gradient - x_gradient), np.nan)
    scale = frame.metadata.mm_per_pixel
    labelled, count = ndimage.label(failure)
    sections = summaries(labelled, strength, scale)
    return {
        "title": "Opposite-side contrast",
        "annotation": vertices.tolist(),
        "statistics": {
            "validated_pixels": int(ready.sum()), "asymmetric_pixels": int(failure.sum()),
            "asymmetric_mm2": rounded(area_mm2(failure.sum(), scale), 6),
            "contrasting_components": count, "spacing_mm": rounded(2 * spacing * scale),
        },
        "contrasts": sections,
        "legend": "Contrast comes from independent paired far-side measurements around each valid detector point.",
    }, {"main": strength, "support": ready, "uncertain": failure, "gradient_vertical": y_gradient, "gradient_horizontal": x_gradient}
