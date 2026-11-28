"""Summarize adjoining survey frames on a measured boundary grid."""

from dataclasses import dataclass

import numpy as np

from .colour import luminance_from_frame
from .spatial import distance_to_invalid, image_grid, sample
from .values import InputError, integer, mapping, member, rounded, sequence, value_range


@dataclass(frozen=True)
class Tile:
    image: np.ndarray
    valid: np.ndarray
    name: str
    offset: tuple[float, float]
    confidence: float


def tile_set(frames, parameters, second_x=None):
    if not 2 <= len(frames) <= 12:
        raise InputError("The section photo overlap needs two to twelve capture tiles.")
    if second_x is not None and parameters.get("tiles") is None:
        coordinates = [{"x": 0, "y": parameters.get("second_y", 0)} for _ in frames]
    else:
        coordinates = sequence(parameters.get("tiles"), "Tile positions", len(frames), len(frames))
    reference = frames[0]
    search_limit = max(reference.shape) * 1.75
    target_scale = reference.metadata.mm_per_pixel
    results = []
    for index, (frame, values) in enumerate(zip(frames, coordinates, strict=True)):
        entry = mapping(values, "Tile position")
        if abs(frame.metadata.mm_per_pixel / target_scale - 1.0) > 0.02:
            raise InputError("Tiles must have comparable section pixel scales (within two percent).")
        if second_x is not None and index == 1:
            x = value_range(second_x, "Second fragment horizontal position (px)", -search_limit, search_limit)
        else:
            x = value_range(entry.get("x", 0), "Tile position x (px)", -search_limit, search_limit)
        y = value_range(entry.get("y", 0), "Tile position y (px)", -search_limit, search_limit)
        weight = value_range(entry.get("confidence", 1.0), "Frame confidence", 0.1, 1.0)
        data, support = luminance_from_frame(frame)
        results.append(Tile(data, support, frame.metadata.name, (x, y), weight))
    if any(abs(value) > 1e-6 for value in results[0].offset):
        raise InputError("The anchor tile must remain at (0, 0).")
    return results


def survey_extent(tiles):
    boxes = []
    for tile in tiles:
        x, y = tile.offset
        height, width = tile.image.shape
        boxes.append((x, y, x + width, y + height))
    corners = np.asarray(boxes)
    min_x, min_y = np.floor(corners[:, :2].min(axis=0)).astype(int)
    max_x, max_y = np.ceil(corners[:, 2:].max(axis=0)).astype(int)
    full = (max_y - min_y, max_x - min_x)
    if max(full) > 1600 or np.prod(full) * len(tiles) > 8_000_000:
        raise InputError("The tile positions create an assembled survey too large for this workstation.")
    return min_x, min_y, full


def _axis_box(tile, min_x, min_y, assembled_shape):
    x, y = tile.offset
    height, width = tile.image.shape
    top = max(0, int(np.floor(y)) - min_y)
    bottom = min(assembled_shape[0], int(np.ceil(y + height)) - min_y)
    left = max(0, int(np.floor(x)) - min_x)
    right = min(assembled_shape[1], int(np.ceil(x + width)) - min_x)
    return slice(top, bottom), slice(left, right)


def _overlap_table(patches, include_at_least):
    data = []
    for i, main in enumerate(patches):
        for j, other in enumerate(patches[i + 1 :], i + 1):
            mutual = np.isfinite(main) & np.isfinite(other)
            count = int(mutual.sum())
            if count < include_at_least:
                continue
            comparison = other[mutual] - main[mutual]
            magnitude = np.percentile(np.abs(comparison), 90)
            data.append(
                {"first_tile": i + 1, "second_tile": j + 1, "paired_pixels": count,
                 "median_difference": rounded(np.median(comparison)), "p90_abs_difference": rounded(magnitude)}
            )
    return data


def _cut_anchor(array, x, y, size):
    return array[-y : -y + size[0], -x : -x + size[1]]


def _support_diagnostics(valid, patches, rejected):
    cross_count = np.sum(np.isfinite(patches), axis=0)
    usable_pixels = int(np.count_nonzero(valid))
    return {
        "assembled_pixels": int(valid.size),
        "measured_pixels": usable_pixels,
        "unmeasured_pixels": int(valid.size - usable_pixels),
        "shared_pixels": int(np.count_nonzero(cross_count >= 2)),
        "conflicting_pixels": int(np.count_nonzero(rejected)),
        "tiles": len(patches),
    }


def _assembly(frames, params, second_x=None):
    tiles = tile_set(frames, params, second_x)
    low_x, low_y, extent = survey_extent(tiles)
    sampling = value_range(params.get("min_support", 0.98), "Required tile support", 0.5, 1)
    feather = value_range(params.get("feather_px", 10), "Feathering distance", 2, 90)
    conflict_c = value_range(params.get("max_conflict", 0.12), "Maximum luminance disagreement", 0.004, 1)
    policy = member(params.get("blend", "interior"), ("interior", "sharp"), "Blend policy")
    grid = image_grid(extent) + [low_x, low_y]
    planes = []
    confidences = []
    for tile in tiles:
        rows, cols = _axis_box(tile, low_x, low_y, extent)
        points = grid[rows, cols] - tile.offset
        data, support = sample(tile.image, tile.valid, points, sampling)
        radial = distance_to_invalid(tile.valid)
        distance, _ = sample(radial, tile.valid, points, sampling)
        normalised = (np.clip(np.nan_to_num(distance), 0.1, feather) / feather) * support * tile.confidence
        plane = np.full(extent, np.nan)
        weights = np.zeros(extent)
        plane[rows, cols] = data
        weights[rows, cols] = np.where(np.isfinite(data), normalised, 0)
        planes.append(plane)
        confidences.append(weights)
    series = np.stack(planes)
    weights = np.stack(confidences)
    valid = np.isfinite(series)
    top = np.max(np.where(valid, series, -np.inf), axis=0)
    bottom = np.min(np.where(valid, series, np.inf), axis=0)
    count = np.sum(valid, axis=0)
    disagreement = np.where(count >= 2, top - bottom, np.nan)
    inconsistent = disagreement > conflict_c
    best_source = np.argmax(weights, axis=0)
    best = np.take_along_axis(series, best_source[None, ...], axis=0)[0]
    if policy == "sharp":
        combined = best
    else:
        total = np.sum(weights, axis=0)
        blended = np.divide(
            np.sum(np.where(valid, series, 0) * weights, axis=0), total,
            out=np.full(extent, np.nan), where=total > 0,
        )
        combined = np.where(inconsistent, best, blended)
    fully_valid = np.isfinite(combined)
    anchor = frames[0].shape
    slice_for_anchor = lambda array: _cut_anchor(array, low_x, low_y, anchor)
    statistics = _support_diagnostics(fully_valid, series, inconsistent)
    report = {
        "title": "Adjacent fragment overlap",
        "statistics": statistics,
        "extent": {"left": int(low_x), "top": int(low_y), "width": int(extent[1]), "height": int(extent[0])},
        "tiles": [
            {"name": tile.name, "tile": i, "x": tile.offset[0], "y": tile.offset[1], "confidence": tile.confidence,
             "visible_support": int(np.isfinite(series[i - 1]).sum())}
            for i, tile in enumerate(tiles, 1)
        ],
        "overlaps": _overlap_table(series, 4),
        "legend": "The review image displays the anchor crop. Registered tile bounds and overlap findings describe the full layout.",
    }
    arrays = {
        "main": slice_for_anchor(combined), "support": slice_for_anchor(fully_valid),
        "uncertain": slice_for_anchor(inconsistent), "contributors": slice_for_anchor(count),
        "disagreement": slice_for_anchor(disagreement), "dominant_tile": slice_for_anchor(best_source.astype(int) + 1),
    }
    diagnostics = {
        "horizontal_px": float(tiles[1].offset[0]) if len(tiles) > 1 else None,
        "paired_pixels": int(statistics["shared_pixels"]),
        "conflicting_pixels": int(statistics["conflicting_pixels"]),
    }
    return report, arrays, diagnostics


def _candidate_survey(frames, params):
    if len(frames) != 2:
        raise InputError("The two measured horizontal positions describe exactly two capture fragments.")
    extent_limit = max(frames[0].shape) * 1.75
    measured = sequence(params.get("candidates"), "Measured horizontal positions", 2, 2)
    positions = sorted({integer(item, "Measured horizontal position (px)", -extent_limit, extent_limit) for item in measured})
    if len(positions) != 2:
        raise InputError("Enter two different measured horizontal positions for the second fragment.")
    paired_limit = integer(params.get("minimum_paired_pixels", 4), "Required paired original pixels", 1, 4000000)
    share_limit = value_range(params.get("maximum_conflict_share", .25), "Maximum conflict share of paired pixels", 0, 1)
    preference = member(params.get("candidate_policy", "paired"), ("paired", "conflict"), "Candidate preference")
    evaluated = []
    for position in positions:
        report, arrays, diagnostics = _assembly(frames, params, position)
        share = diagnostics["conflicting_pixels"] / diagnostics["paired_pixels"] if diagnostics["paired_pixels"] else None
        qualifies = diagnostics["paired_pixels"] >= paired_limit and share is not None and share <= share_limit
        evaluated.append(
            {
                "horizontal_px": position, "paired_pixels": diagnostics["paired_pixels"],
                "conflicting_pixels": diagnostics["conflicting_pixels"], "conflict_share": share,
                "meets_limits": bool(qualifies), "report": report, "arrays": arrays,
            }
        )
    failing = [item for item in evaluated if not item["meets_limits"]]
    if failing:
        measured_text = ", ".join(
            f"{item['horizontal_px']:g} px ({item['paired_pixels']} paired, "
            f"{item['conflicting_pixels']} conflicts, share {rounded(item['conflict_share'] or 0, 4)})"
            for item in evaluated
        )
        raise InputError(
            "Both measured horizontal positions must meet the paired pixel and conflict share limits. "
            f"Measured: {measured_text}."
        )
    if preference == "conflict":
        adopted = min(evaluated, key=lambda item: (item["conflicting_pixels"], -item["paired_pixels"], item["horizontal_px"]))
    else:
        adopted = max(evaluated, key=lambda item: (item["paired_pixels"], -item["conflicting_pixels"], -item["horizontal_px"]))
    report, arrays = adopted["report"], adopted["arrays"]
    report["statistics"].update(
        {"paired_pixels": adopted["paired_pixels"], "conflict_share": rounded(adopted["conflict_share"], 5)}
    )
    report["candidates"] = [
        {
            "horizontal_px": item["horizontal_px"], "paired_pixels": item["paired_pixels"],
            "conflicting_pixels": item["conflicting_pixels"], "conflict_share": rounded(item["conflict_share"], 5),
            "meets_limits": item["meets_limits"], "adopted": item is adopted,
        }
        for item in evaluated
    ]
    report["adopted"] = {
        "horizontal_px": adopted["horizontal_px"], "candidate_policy": preference,
        "paired_pixels": adopted["paired_pixels"], "conflicting_pixels": adopted["conflicting_pixels"],
        "conflict_share": rounded(adopted["conflict_share"], 5),
        "minimum_paired_pixels": paired_limit, "maximum_conflict_share": share_limit,
    }
    report["legend"] = (
        "The adopted second-fragment horizontal position is recorded with the saved finding. "
        "Paired pixels are original measurements present in both fragments; the conflict share is their "
        "fraction whose luminance disagreement exceeds the conflict threshold."
    )
    return report, arrays


def assemble_survey(frames, params):
    if "candidates" in params:
        return _candidate_survey(frames, params)
    if params.get("tiles") is None:
        raise InputError("Enter the second fragment's two measured horizontal positions as {\"candidates\": [x1, x2]}.")
    report, arrays, _ = _assembly(frames, params)
    return report, arrays
